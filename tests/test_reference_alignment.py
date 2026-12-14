from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from federation.alignment import (CLASSES, RULES, Prediction, aggregate_reference,
                                  reference_kl)
from federation.comm import CommunicationManager
from federation.config import FederatedConfig
from federation.logger import FederatedLogger
from federation.reference_round import reserve_references
import run_federated_qwenvl as train


IDS = ("A", "B", "C")
Z = torch.arange(15.).view(3, 5) * torch.tensor([1., -1., .3, -.2, .1])
P = Prediction(1, IDS, CLASSES, Z, "v", 0)
Q = replace(P, client_id=4, logits=Z.flip(1))


def agg(packets, mem=None, **kw):
    return aggregate_reference(packets, IDS, "v", 0, {} if mem is None else mem, **kw)


@pytest.mark.parametrize("rule", RULES)
def test_permutations(rule):
    mem = {("v", s): row for s, row in zip(IDS, Z)}
    expected = agg([P, Q], mem.copy(), rule=rule)
    shuffled = replace(Q, ids=("C", "A", "B"), classes=CLASSES[::-1],
                       logits=Q.logits[[2, 0, 1]].flip(1))
    out = agg([shuffled, P], mem.copy(), rule=rule)
    assert out.client_ids == (1, 4)
    torch.testing.assert_close(out.logits, expected.logits)
    torch.testing.assert_close(out.kl, expected.kl)
    torch.testing.assert_close(out.weights, expected.weights)
    assert out.kl[0].abs() < 1e-6 and out.kl[1] > 0
    if rule == "average":
        torch.testing.assert_close(out.logits, (P.logits + Q.logits) / 2)
    if rule == "vfe":
        torch.testing.assert_close(out.weights, (-(out.kl + .1 * out.entropy)).softmax(0))


@pytest.mark.parametrize("bad", [
    dict(ids=("A", "B", "B")), dict(ids=("A", "B", "D")),
    dict(classes=CLASSES[:-1] + ("unknown",)), dict(version="stale"),
    dict(round_id=1), dict(logits=Z[:, :-1]), dict(logits=Z * float("nan")),
    dict(client_id=1),
])
def test_reject_bad_packet(bad):
    with pytest.raises(ValueError):
        agg([P, replace(Q, **bad)])


def test_cold_start_mask_and_prior_identity():
    mem = {}
    out = agg([replace(P, ids=("A",), logits=Z[:1]),
               replace(Q, ids=("A", "C"), logits=Q.logits[[0, 2]])], mem)
    assert out.valid.tolist() == [True, False, True]
    assert out.effective.tolist() == [[.5, 0, 0], [.5, 0, 1]]
    assert ("v", "B") not in mem
    torch.testing.assert_close(mem["v", "C"], Q.logits[2])
    nxt = aggregate_reference([replace(Q, round_id=1)], IDS[::-1], "v", 1, mem)
    assert nxt.warm.tolist() == [True, False, True]
    torch.testing.assert_close(nxt.logits, Q.logits.flip(0))
    assert not agg([replace(P, ids=(), logits=Z[:0])]).valid.any()


def test_missing_warm_rows_renormalized():
    mem = {("v", s): row for s, row in zip(IDS, Z)}
    out = agg([P, Q, replace(Q, client_id=6, ids=("B", "A"),
                             logits=Q.logits[[1, 0]])], mem)
    assert out.effective[2, 2] == 0
    torch.testing.assert_close(out.effective[:2, 2], out.weights[:2] / out.weights[:2].sum())
    torch.testing.assert_close(out.effective.sum(0), torch.ones(3))


def test_kd_joins_by_id_and_masks_gradients():
    teacher = Z.clone().requires_grad_()
    out = agg([replace(P, ids=("A", "C"), logits=teacher[[0, 2]])])
    student = torch.zeros_like(Z, requires_grad=True)
    kd = reference_kl(student, IDS[::-1], out, 3.)
    torch.testing.assert_close(kd, reference_kl(student.flip(0), IDS, out, 3.))
    kd.backward()
    assert teacher.grad is None
    assert student.grad[1].abs().sum() == 0 and student.grad[0].abs().sum() > 0
    with pytest.raises(ValueError):
        reference_kl(student, ("A", "B", "D"), out, 3.)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 5)
        self.seen = []

    def forward(self, images, points, mode):
        self.seen.append((torch.is_grad_enabled(), points[:, 0].tolist()))
        return self.fc(points)


def collate(rows):
    return {k: torch.stack([r[k] for r in rows]) if k in ("labels", "pointclouds")
            else [r[k] for r in rows] for k in rows[0]}


def test_real_driver_three_rounds(tmp_path, monkeypatch):
    torch.manual_seed(1)
    cfg = FederatedConfig(reference_size=3, batch_size=2, num_clients=2, num_workers=0,
                          num_rounds=3, attack_ratio=0., client_attack_mode="fixed")
    data = [dict(images=np.zeros((2, 2)), pointclouds=torch.tensor([float(i), 1., .1]),
                 sample_tokens=str(i), labels=torch.tensor(0), attack_types="normal")
            for i in range(11)]
    logger = FederatedLogger(str(tmp_path), False)
    monkeypatch.setattr(train, "create_model", lambda cfg: Tiny())
    monkeypatch.setattr(train, "custom_collate_fn", collate)
    pool, version, private = reserve_references(data, cfg, collate)
    clients = train.setup_clients(cfg, data, "cpu", logger, private, pool[0])
    server = SimpleNamespace(references=(pool, version), reference_prior={},
                             reference_ids={s for b in pool for s in b["sample_tokens"]})
    assert len(server.reference_ids) == 3
    assert set(private).isdisjoint(map(int, server.reference_ids))
    assert "labels" not in pool[0]
    for r in range(3):
        out = train.run_federated_round(r, clients, server, cfg, CommunicationManager(), logger)
        logger.add_round_metrics(out)
        assert all(w == (r == 2) for w in out["reference"]["warm"])
        for client in clients:
            upload, private_step, kd_step = client.model.seen[-3:]
            assert not upload[0] and kd_step[0] and private_step[0]
            assert upload[1] == kd_step[1]
            assert set(private_step[1]) <= set(private)
        assert all(x["grad_norm"] > 0 for x in out["client_metrics"])
    logger.save_metrics()
    assert len(server.reference_prior) == 3


def test_full_training_entry(tmp_path, monkeypatch):
    # Exercise the real trainer and its logging with a tiny CPU-only fixture.
    class Data(list):
        def get_statistics(self):
            return {}

    data = Data(dict(images=np.zeros((2, 2)), pointclouds=torch.randn(3),
                     sample_tokens=str(i), labels=torch.tensor(0), attack_types="normal")
                for i in range(9))
    monkeypatch.setattr(train, "ATTACK_DATASET_AVAILABLE", True)
    monkeypatch.setattr(train, "create_attack_dataset", lambda **kw: data, raising=False)
    monkeypatch.setattr(train, "attack_collate_fn", collate, raising=False)
    monkeypatch.setattr(train, "create_model", lambda cfg: Tiny())
    monkeypatch.setattr(train, "custom_collate_fn", collate)
    monkeypatch.setattr(FederatedLogger, "plot_training_curves", lambda self: None)
    cfg = FederatedConfig(reference_size=2, batch_size=2, num_clients=2, num_workers=0,
                          num_rounds=2, attack_ratio=0., client_attack_mode="fixed",
                          save_dir=str(tmp_path), log_dir=str(tmp_path), use_attack_dataset=True,
                          device="cpu", verbose=False)
    cfg.validate()
    rounds = train.run_federated_training(cfg)
    assert rounds[0]["reference"]["warm"] == [False, False]
    assert rounds[1]["reference"]["warm"] == [True, True]
    assert rounds[1]["reference"]["ids"] == rounds[0]["reference"]["ids"]


def test_illustration_r4_reproduces_two_to_one_ratio():
    # Identical first and third clients, with temperature chosen to give
    # client 2 half the relative weight of client 1 on the common A/B rows.
    packets = [P, replace(Q, ids=("C", "A", "B"), logits=Q.logits[[2, 0, 1]]),
               replace(P, client_id=8, ids=("B", "A"), logits=P.logits[[1, 0]])]
    memory = {("v", s): v for s, v in zip(IDS, Z)}
    scores = agg(packets, memory.copy()).energy
    tau = (scores[1] - scores[0]).item() / np.log(2)
    result = agg(packets, memory, tau=tau)
    torch.testing.assert_close(result.weights, torch.tensor([.4, .2, .4]))
    torch.testing.assert_close(result.effective[:, 2], torch.tensor([2 / 3, 1 / 3, 0.]))
    torch.testing.assert_close(result.logits[2], (2 * P.logits[2] + Q.logits[2]) / 3)


def test_generation_without_eligible_defense_samples():
    from federation.reference_round import update

    class Auxiliary(Tiny):
        def _train_generation_forward(self):
            pass

        def forward(self, images, points, mode, **kwargs):
            y = self.fc(points)
            if mode == "train_generation":
                return dict(cls_logits=y, detect_loss=y.square().mean(), defend_loss=0.)
            return y

    model = Auxiliary()
    cfg = FederatedConfig(reference_size=3, train_generation=True, beta=0.)
    cfg.validate()
    client = SimpleNamespace(device="cpu", model=model,
                             optimizer=torch.optim.SGD(model.parameters(), lr=.01))
    private = dict(images=[], pointclouds=torch.ones(2, 3), labels=torch.zeros(2, dtype=torch.long),
                   attack_types=["normal", "normal"])
    ref = dict(images=[], pointclouds=torch.zeros(3, 3), sample_tokens=IDS)
    metrics = update(client, private, ref, agg([P, Q]), cfg)
    assert metrics["defend"] == 0.
    assert metrics["loss"] == pytest.approx(cfg.alpha * metrics["ce"] +
                                              cfg.generation_beta * metrics["detect"])
