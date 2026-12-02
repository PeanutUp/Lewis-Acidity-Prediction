# Frozen screening models

The two recipes use the checkpoints from the manuscript experiments. Each
entry records both its loadable archive SHA-256 and the original training
checkpoint SHA-256. Prediction verifies the archived bytes before loading
weights.

| Recipe | Geometry | Checkpoints |
| --- | --- | --- |
| [`ensemble_pbeh.json`](ensemble_pbeh.json) | PBEh-3c | Three DimeNet++, two EGNN, one direction-supervised ViSNet |
| [`ensemble_xtb.json`](ensemble_xtb.json) | GFN2-xTB | Three xTB-specialized DimeNet++ |

Run `python scripts/restore_artifacts.py` from the repository root to restore
the shared DimeNet++ and EGNN archives in `checkpoints/`. The supervised
ViSNet and three xTB archives are stored here as gzip-compressed copies of
their original training checkpoints. The [run records](../../reports/pocket/training_runs.json)
document the training settings and [the evaluation report](../../reports/pocket/README.md)
documents the comparisons.
