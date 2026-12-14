# Reference alignment for federated distillation

This branch implements a **revised protocol**. Historical training curves and
accuracy tables predate this change. The alignment tests establish correspondence
and gradient flow. They give no estimate of real model accuracy or robustness.

## What the two reviewers asked

* **R1.1 and R1.2** ask what makes the uploaded predictions comparable and
  which input receives the soft label. In the simulator we reserve training
  examples before partitioning private data. Every participating model sees
  the same cached image and sampled point cloud for each reference. Labels
  are discarded from that cache. A private example receives CE and any
  configured generation supervision. A second differentiable forward computes
  temperature-scaled KL against a detached teacher for that same reference ID.
  Shared parameters carry the update back to private predictions.
* **R2.1** asks what Align does beyond matching dimensions. In
  `federation/alignment.py`, prediction packets carry the reference version,
  round, ID sequence and class dictionary. The server checks these fields and
  permutes both axes before scoring, independent of arrival order. Unknown
  classes, stale packets, nonfinite values and duplicate IDs are rejected.
  Missing rows never count as zero predictions. A client with no row receives
  no weight on that input. No valid reporter means no target or prior update.
* **R2.2 and R2.3** ask what is scored. On previously visited references
  common to reporting clients, average KL(q_client || p_previous) and Shannon
  entropy per client. Use the configured score, then softmax its negative
  divided by tau. For a warm row restrict these client weights to its reporters
  and renormalize. New rows use a uniform mean. Without common history,
  weights are uniform. Keep the previous aggregate by cache version and ID.
  No client label or malicious flag enters the scoring function. A low weight
  is evidence of relative disagreement or uncertainty, not attacker identity.

## Run

From the repository root with the original model and training dataset available:

```sh
python run_federated_qwenvl.py --reference_size 8 --batch_size 2 \
  --num_rounds 12 --reference_rule vfe --free_energy_mode kl_entropy \
  --temperature 1 --tau 1 --no_save_model
python -m pytest -q tests/test_reference_alignment.py
```

The values above illustrate the interface. Use matching prediction and weighting
temperatures for the single-temperature paper notation. Run `average`,
`kl_only`, `entropy_only` and `vfe` with identical seeds and inputs in
separate output directories. Entropy-only retains the entropy coefficient.
Each round uses one cached batch in cyclic order. The first full pass is a
uniform warm-up. With eight examples and batch size two, scoring begins in
round five. Check the manifest digest and warm flags across runs. Use the
single-process five-class classifier and disable optional server training.
The old CLI without a positive reference size remains positional for historical
reproduction. Do not use it to demonstrate semantic alignment.

## Interpretation and limits

* Use genuinely train-only data. The driver splits by example, not by scene.
  Define scene-disjoint evaluation splits upstream. The reference cache uses
  the clean base training dataset, so check scene and condition coverage before
  making claims about transfer. In a distributed implementation a shared
  reference cache must be legitimately available to all sites.
* The simulator shares a single in-memory cache and generates complete packets.
  Partial or reordered returns are tested separately. IDs and version checks
  detect mismatches but cannot authenticate an untrusted model's actual input.
* In metrics JSON, `reference.diagnostics` contains KL, entropy, the selected
  rule's score, training accuracy, macro-F1, loss components and gradient norm.
  Zero score in warm-up denotes no history. Inspect `effective` for per-row
  weights. The inherited best checkpoint heuristic uses local batch training
  F1. Never report it as held-out performance or tune on a test set.
* Communication counts include serialized logits with one broadcast. Metadata,
  transport overhead and initial cache distribution are excluded. Start a new
  run with empty priors. In-memory references are not checkpointed.

For a supervised-only ablation in this path, set `--beta 0` to retain CE
while zeroing the reference KL coefficient. The raw KL is still logged.
The Fig. R4 test chooses a temperature solely to reproduce the illustrative
0.4 / 0.2 / 0.4 weights. This fixture is independent of training settings.
