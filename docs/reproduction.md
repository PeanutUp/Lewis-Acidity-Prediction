# Train and evaluate

Follow the [installation instructions](../README.md#quick-start) and run the
commands from the repository root. For CUDA 12.4, install the PyTorch 2.6.0 wheel
from `https://download.pytorch.org/whl/cu124` in the installation step. The commands
below use `cuda:0`. Use `--device cpu` for CPU runs.

## Prepare FIA49k

```bash
fia-prepare --data-dir .data
python -m lewis_acidity.pocket_targets --frame donors --output .data/pocket-donor-poses.npz
```

Preparation uses the official splits, the PBEh-3c free-acid geometries and the
DSD-BLYP FIA reference. Direction labels come from aligning each optimized
fluoride adduct to its free acid with a donor-weighted proper rotation.

## Train

```bash
fia-train --kind visnet --vector-norm --readout sum --hidden 96 --layers 5 \
  --pocket directional --pose-targets .data/pocket-donor-poses.npz --pose-weight 0.025 \
  --batch-size 64 --lr 0.0007 --ema-decay 0.995 --epochs 48 --seed 1 \
  --device cuda:0 --output runs/vector-norm-pose-s1
```

The model places probes along local donor axes, pairwise normals and the
direction opposite the donor vector sum. It aggregates atomic features over
Gaussian shells and projects acceptor vectors along each direction. The weighted
probe features correct the base FIA estimate. The largest weight among the
physical probes selects the coordination direction. Training combines standardized
FIA absolute error with cross-entropy against the aligned direction labels.
Checkpoint selection uses validation FIA MAE.

The affinity-only probe variant uses the same command with the pose options
omitted. Use `--pocket isotropic` for isotropic features or `--pocket none` for
standard ViSNet, also with the pose options omitted.

## Evaluate

```bash
checkpoint=checkpoints/screening/vector-norm-pose-s1.pt.gz
fia-evaluate "$checkpoint" --device cuda:0 --output outputs/evaluation
python -m lewis_acidity.pocket_diagnostics "$checkpoint" \
  --targets .data/pocket-donor-poses.npz --split test --device cuda:0 \
  --output outputs/evaluation
```

These commands use the bundled checkpoint. Set `checkpoint` to
`runs/vector-norm-pose-s1/best.pt` to evaluate your training run. FIA metrics use
each complete partition. Angular errors use test acids with eligible aligned
adducts. On the FIA49k main test, the bundled checkpoint has an FIA MAE of
11.26 kJ/mol and a median direction error of 15.1° across 4,297 eligible acids.
