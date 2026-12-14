"""Reference-keyed aggregation for the five-class federated distillation task."""
from dataclasses import dataclass
import math
from typing import Tuple

import torch
import torch.nn.functional as F

CLASSES = ("normal", "adversarial_patch", "sensor_spoofing", "physical_attack", "data_poisoning")
RULES = ("average", "kl_only", "entropy_only", "vfe")


@dataclass(frozen=True)
class Prediction:
    client_id: int
    ids: Tuple[str, ...]
    classes: Tuple[str, ...]
    logits: torch.Tensor
    version: str
    round_id: int


@dataclass(frozen=True)
class Consensus:
    ids: tuple
    logits: torch.Tensor
    valid: torch.Tensor
    client_ids: tuple
    present: torch.Tensor
    kl: torch.Tensor
    entropy: torch.Tensor
    energy: torch.Tensor
    weights: torch.Tensor
    effective: torch.Tensor
    warm: torch.Tensor


def unique_ids(ids):
    if isinstance(ids, str) or len(set(ids)) != len(ids) or any(
            not isinstance(s, str) or not s for s in ids):
        raise ValueError("Expected unique nonempty reference IDs")


def align_logits(packets, reference_ids, version, round_id):
    """Return [client, reference, class] and a validity mask, never positional padding."""
    unique_ids(reference_ids)
    if not packets or not reference_ids or not version:
        raise ValueError("Empty round or reference manifest")
    rows = {s: j for j, s in enumerate(reference_ids)}
    clients = tuple(sorted(p.client_id for p in packets))
    if len(set(clients)) != len(clients):
        raise ValueError("Duplicate client")
    z = torch.zeros(len(clients), len(rows), len(CLASSES), dtype=torch.float32)
    present = torch.zeros(z.shape[:2], dtype=torch.bool)
    for k, packet in enumerate(sorted(packets, key=lambda p: p.client_id)):
        unique_ids(packet.ids)
        if packet.version != version or packet.round_id != round_id:
            raise ValueError("Stale or incompatible reference packet")
        if not set(packet.ids) <= rows.keys():
            raise ValueError("Unexpected reference ID")
        if len(packet.classes) != len(CLASSES) or set(packet.classes) != set(CLASSES):
            raise ValueError("Incompatible class dictionary")
        x = packet.logits.detach().to(device="cpu", dtype=z.dtype)
        if x.shape != (len(packet.ids), len(CLASSES)) or not torch.isfinite(x).all():
            raise ValueError("Bad logit shape or nonfinite value")
        dest = [rows[s] for s in packet.ids]
        z[k, dest] = x[:, [packet.classes.index(c) for c in CLASSES]]
        present[k, dest] = True
    return clients, z, present


@torch.no_grad()
def aggregate_reference(packets, ids, version, round_id, memory, rule="vfe",
                        temperature=3., tau=1., entropy_weight=.1):
    """Use a client-level score, then renormalize over reporters of each reference.

    Memory is scoped to this run. Cold references are averaged without scoring.
    Only common, previously observed rows enter comparisons between clients.
    """
    if rule not in RULES or not all(map(math.isfinite, (temperature, tau, entropy_weight))) or (
            min(temperature, tau) <= 0 or entropy_weight < 0):
        raise ValueError("Invalid rule or temperature/entropy parameters")
    clients, z, present = align_logits(packets, ids, version, round_id)
    keys = [(version, s) for s in ids]
    warm = torch.tensor([key in memory for key in keys])
    valid = present.any(0)
    active = present.any(1)
    common = warm & present[active].all(0) & valid
    kl = torch.zeros(len(clients))
    entropy = torch.zeros_like(kl)
    if common.any():
        prev = torch.stack([memory[key] for key, use in zip(keys, common) if use])
        log_p = F.log_softmax(prev / temperature, dim=-1)
        log_q = F.log_softmax(z[active][:, common] / temperature, dim=-1)
        q = log_q.exp()
        kl[active] = (q * (log_q - log_p)).sum(-1).mean(-1)
        entropy[active] = -(q * log_q).sum(-1).mean(-1)
    energy = {"average": torch.zeros_like(kl), "kl_only": kl,
              "entropy_only": entropy_weight * entropy,
              "vfe": kl + entropy_weight * entropy}[rule]
    scores = -energy / tau
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite reliability score")
    weights = torch.zeros_like(scores)
    weights[active] = scores[active].softmax(0)
    # Mask *before* softmax so even a low-weight sole reporter gets weight one.
    effective = torch.zeros_like(present, dtype=z.dtype)
    per_row = scores[:, None] * warm[None, :]
    effective[:, valid] = per_row[:, valid].masked_fill(~present[:, valid], -torch.inf).softmax(0)
    teacher = (effective.unsqueeze(-1) * z).sum(0)
    for j, key in enumerate(keys):
        if valid[j]:
            memory[key] = teacher[j].clone()
    return Consensus(tuple(ids), teacher, valid, clients, present, kl, entropy,
                     energy, weights, effective, warm)


def reference_kl(student, ids, consensus, temperature):
    """Join by ID again on the student side. Invalid targets have zero gradient."""
    unique_ids(ids)
    if set(ids) != set(consensus.ids) or student.shape != consensus.logits.shape:
        raise ValueError("Student and teacher must evaluate the same reference manifest")
    index = {s: j for j, s in enumerate(consensus.ids)}
    order = [index[s] for s in ids]
    mask = consensus.valid[order].to(student.device)
    if not mask.any():
        return student.sum() * 0.
    teacher = consensus.logits[order].detach().to(student.device)[mask]
    return F.kl_div(F.log_softmax(student[mask].float() / temperature, -1),
                    F.softmax(teacher / temperature, -1),
                    reduction="batchmean") * temperature ** 2
