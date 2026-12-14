"""Single-process aligned rounds. Raw private batches never enter the teacher."""
import hashlib
import json

import torch
import torch.nn.functional as F

from .alignment import CLASSES, Prediction, aggregate_reference, reference_kl, unique_ids
from .utils import aggregate_metrics, compute_metrics


def reserve_references(dataset, config, collate):
    """Materialize a train-only cache once, including any point-cloud subsampling."""
    n = config.reference_size
    if not 0 < n <= len(dataset) - config.num_clients:
        raise ValueError("Reserve at least one private training example per client")
    if hasattr(dataset, "samples") and len(set(dataset.samples)) != len(dataset):
        raise ValueError("Training sample tokens must be unique before splitting")
    permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(config.seed))
    indices = permutation[:n].tolist()
    pool = []
    for start in range(0, n, config.batch_size):
        raw = collate([dataset[i] for i in indices[start:start + config.batch_size]])
        pool.append({key: raw[key] for key in ("images", "pointclouds", "sample_tokens")})
    ids = [s for b in pool for s in b["sample_tokens"]]
    unique_ids(ids)
    if len(ids) != n:
        raise ValueError("Incomplete reference manifest")
    digest = hashlib.sha256(json.dumps([ids, CLASSES]).encode())
    for b in pool:
        digest.update(b["pointclouds"].contiguous().numpy().tobytes())
        for image in b["images"]:
            digest.update(image.tobytes())
    return pool, digest.hexdigest(), permutation[n:].tolist()


def predict(model, ref, device):
    return model(ref["images"], ref["pointclouds"].to(device), mode="train")


def update(client, private, ref, target, cfg):
    """One private supervised branch and a separate differentiable reference pass."""
    model = client.model
    model.train()
    labels = private["labels"].to(client.device)
    points = private["pointclouds"].to(client.device)
    for _ in range(cfg.local_epochs):
        client.optimizer.zero_grad()
        if cfg.train_generation:
            if not hasattr(model, "_train_generation_forward"):
                raise ValueError("Generation requested but this model lacks auxiliary supervision")
            out = model(private["images"], points, mode="train_generation",
                        labels=labels, attack_types_gt=private["attack_types"])
            logits = out["cls_logits"]
            # Enhanced models can return the Python scalar 0.0 when a batch
            # contains no examples eligible for an auxiliary task.
            detect = torch.as_tensor(out["detect_loss"], device=client.device)
            defend = torch.as_tensor(out["defend_loss"], device=client.device)
        else:
            logits = model(private["images"], points, mode="train")
            detect = defend = logits.new_zeros(())
        ce = F.cross_entropy(logits, labels)
        kd = reference_kl(predict(model, ref, client.device), ref["sample_tokens"],
                          target, cfg.temperature)
        loss = cfg.alpha * ce + cfg.beta * kd
        if cfg.train_generation:
            loss = (cfg.generation_alpha * loss + cfg.generation_beta * detect
                    + cfg.generation_gamma * defend)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        client.optimizer.step()
    metrics = compute_metrics(logits.detach().argmax(-1).cpu().numpy(), labels.cpu().numpy())
    return dict(loss=loss.item(), ce=ce.item(), kd=kd.item(), detect=detect.item(),
                defend=defend.item(), grad_norm=float(grad), num_samples=len(labels),
                **{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1_score", "macro_f1")})


def run_reference_round(round_id, clients, server, config, comm, logger, upload_transform):
    pool, version = server.references
    ref = pool[round_id % len(pool)]
    ids = tuple(ref["sample_tokens"])
    clients = sorted(clients, key=lambda c: c.client_id)
    packets = []
    comm.reset_round_stats()
    logger.log_round_start(round_id, len(clients))
    with torch.no_grad():
        for client in clients:
            client.model.eval()
            logits = predict(client.model, ref, client.device)
            if getattr(client, "is_malicious", False) and config.enable_logit_poisoning:
                logits = upload_transform(logits, config.logit_poisoning_target,
                                          config.logit_poisoning_strength)
            comm.serialize_logits(logits)
            packets.append(Prediction(client.client_id, ids, CLASSES, logits, version, round_id))
    result = aggregate_reference(packets, ids, version, round_id, server.reference_prior,
                                 config.reference_rule, config.temperature, config.tau,
                                 config.lambda_entropy)
    comm.serialize_logits(result.logits)
    rows = []
    for k, client in enumerate(clients):
        private = next(iter(client.data_loader))
        if set(private["sample_tokens"]).intersection(server.reference_ids):
            raise ValueError("Reference/private split overlap")
        metrics = update(client, private, ref, result, config)
        rows.append(dict(client_id=client.client_id, weight=result.weights[k].item(),
                         free_energy=result.energy[k].item(), kl=result.kl[k].item(),
                         entropy=result.entropy[k].item(),
                         is_malicious=bool(getattr(client, "is_malicious", False)), **metrics))
    avg = aggregate_metrics(rows)
    logger.log_round_end(round_id, avg)
    return dict(round_id=round_id, client_metrics=rows, avg_metrics=avg,
                free_energies=result.energy.tolist(), weights=result.weights.tolist(),
                communication=comm.get_communication_stats(),
                reference=dict(ids=ids, version=version, warm=result.warm.tolist(),
                               valid=result.valid.tolist(), effective=result.effective.tolist(),
                               rule=config.reference_rule, client_order=result.client_ids,
                               metric_scope="private training batch, before last local step",
                               traffic_scope="serialized logits, one broadcast, no cache or metadata",
                               diagnostics=rows))
