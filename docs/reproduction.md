# Reproduce the fluoride-probe study

Follow the [installation instructions](../README.md#quick-start), then install
the [benchmark requirements](../requirements-benchmark.txt) for training and
analysis. Use matching PyTorch Geometric extension wheels for the active
PyTorch build. All commands run from the repository root.

## Prepare free acids and direction targets

```bash
fia-prepare --data-dir .data
python -m lewis_acidity.pocket_targets --frame donors --output .data/pocket-donor-poses.npz
```

Data preparation downloads the versioned FIA49k assets, checks their
fingerprints and writes one PBEh-3c free-acid geometry per molecule to
`.data/la-PBEh3c.npz`. The official training, validation and six test partitions
are aligned by molecule ID. The direction targets come from aligning the
optimized fluoride adduct to the acid in the donor frame. Only eligible
training directions enter the auxiliary loss.

Run `fia-prepare --geometry la-GFN2xTB` to prepare the independent GFN2-xTB
geometry source. Use `python -m lewis_acidity.grouped --grouping scaffold` to
prepare the additional scaffold split using complete multisets of generic
ligand scaffolds.

## Train and evaluate the proposed model

```bash
fia-train --kind visnet --vector-norm --readout sum --hidden 96 --layers 5 \
  --pocket directional --pose-targets .data/pocket-donor-poses.npz --pose-weight 0.025 \
  --batch-size 64 --lr 0.0007 --ema-decay 0.995 --epochs 48 --seed 1 \
  --device cuda:0 --output runs/vector-norm-pose-s1

fia-evaluate runs/vector-norm-pose-s1/best.pt --device cuda:0
python -m lewis_acidity.pocket_diagnostics runs/vector-norm-pose-s1/best.pt \
  --targets .data/pocket-donor-poses.npz --split test --device cuda:0 \
  --output runs/vector-norm-pose-s1
```

Checkpoint selection uses validation FIA. The FIA evaluator scores the test
partitions separately, and the direction evaluator reports angular error on
molecules with eligible aligned adducts. Use the checkpoint under
[`checkpoints/screening/`](../checkpoints/screening/) to replay the released model.

## Reproduce the model comparisons

The [training records](../reports/pocket/training_runs.json) give the published
settings. Use the shared ViSNet command above with these changes and a distinct
output directory for each ablation.

| ViSNet arm | Probe options |
| --- | --- |
| Standard ViSNet | `--pocket none`, omit pose options |
| Isotropic control | `--pocket isotropic`, omit pose options |
| Directional probes | `--pocket directional`, omit pose options |
| Adduct-guided probes | `--pocket directional --pose-targets .data/pocket-donor-poses.npz --pose-weight 0.025` |

The DimeNet++ and EGNN comparisons use the two maintained model implementations
under [`lewis_acidity/`](../lewis_acidity/). Use seeds 1, 2 and 3 with distinct
run directories.

```bash
fia-train --kind dimenet --readout sum --batch-size 32 --seed 1 \
  --device cuda:0 --output runs/dimenet-s1
fia-train --kind egnn --layers 7 --readout sum --seed 1 \
  --device cuda:0 --output runs/egnn-sum-s1
```

Use `fia-evaluate` with the corresponding checkpoint before aggregating
predictions. The [benchmark experiment records](../reports/experiment_plan.json)
describe the radial, composition-only and electronic-feature controls.

## Restore predictions and run the screening ensembles

```bash
python scripts/restore_artifacts.py
fia-predict --ensemble checkpoints/screening/ensemble_pbeh.json \
  --xyz examples/geometries/P_3_YB005906_pbeh.xyz --center-index 0 \
  --output outputs/pbeh.csv
fia-predict --ensemble checkpoints/screening/ensemble_xtb.json \
  --xyz examples/geometries/P_3_YB005906_xtb.xyz --center-index 0 \
  --output outputs/xtb.csv
```

The first recipe uses weights selected on validation predictions and combines
three DimeNet++, two EGNN and one direction-supervised ViSNet model. The second
contains three DimeNet++ checkpoints fine-tuned for GFN2-xTB geometries. For
scores and the alternative-geometry training schedule, see the
[screening results](../reports/pocket/README.md). Archived predictions include
explicit molecule IDs and partition labels. The
[storage manifest](../artifacts/storage_manifest.json) holds the checksums.

## Chemical diagnostics and quantum refinement

```bash
python -m lewis_acidity.chemistry
python -m lewis_acidity.reorganization
python -m lewis_acidity.chemistry_insights
python -m lewis_acidity.binding_inputs --split test --output runs/binding-input-controls
python -m lewis_acidity.refinement
```

The adduct-dependent tier uses low-level affinity from a paired acid and
adduct calculation. This is a separate input protocol from free-acid
screening. The [binding-response report](../reports/binding_response/README.md)
documents the observed-input controls, scaffold transfer and refinement
budget comparisons. The
[directional evidence report](../reports/pocket/claim_evidence/README.md)
covers the steric-only direction baseline, the joint direction/FIA error
analysis and the P(III) comparison.

## Recreate direction and steric maps

Install the [figure requirements](../requirements-figures.txt). Follow the
[direction-map workflow](../reports/pocket/directional_maps/README.md) for
the masking analysis and held-out examples, and the
[SambVca instructions](../reports/pocket/directional_maps/sambvca/README.md)
for the steric maps. The published tables and case data are included in `reports/`.

Run `python -m pytest -q` to check the geometry parser, partition isolation,
checkpoint compatibility, model invariance and direction supervision.
