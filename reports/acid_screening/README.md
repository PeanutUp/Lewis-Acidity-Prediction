# Direct FIA prediction from one free-acid structure

Each inference uses one optimized free-acid XYZ and the accepting atom index.
The gas-phase target is the released FIA49k DSD-BLYP reference in kJ/mol.

## Complementary geometric models

The ensemble fits nonnegative weights on validation predictions. Five-fold
cross-validation grouped by ligand-scaffold combination selects between global
weights and weights conditioned on the accepting element. Global weights were
selected for each evaluated ensemble. The checkpoint identities and weights
were frozen for test scoring.

| Predictor | Networks | Main test MAE | Additional test sets, pooled MAE |
| --- | ---: | ---: | ---: |
| Original DimeNet++ | 3 | 10.29 | 15.00 |
| Two DimeNet++ + one EGNN | 3 | 10.20 | 14.97 |
| DimeNet++ + EGNN | 6 | 10.01 | 14.56 |
| DimeNet++ + EGNN + radial | 9 | 9.98 | 14.55 |

The six-network ensemble uses 74.94% DimeNet++ and 25.06% EGNN, with equal
shares within a model family. Its main-test MAE gain is 0.283 kJ/mol (paired
95% interval 0.230–0.336). For the 1,343 main-test molecules whose ligand-scaffold
combinations were absent from training and validation, the gain is 0.263
kJ/mol (0.114–0.405). P(III) MAE decreases from 17.48 to 16.95 kJ/mol.
The five additional FIA49k test sets contribute 2,920 molecules to the pooled
result. Individual test-group results are in the metrics tables.

At three networks, the main-test gain is 0.086 kJ/mol (0.010–0.156).
The corresponding pooled gain on the five additional test sets is 0.027
kJ/mol (−0.143 to 0.196). Counts describe networks evaluated per structure.

For local screening with the six-network recipe:

```bash
python -m lewis_acidity.predict --ensemble reports/acid_screening/ensemble_six.json \
  --xyz acid.xyz --center-index 0 --output predictions.csv
```

The recipe references the existing checkpoints under `runs/` and verifies their
hashes at load. `lewis_acidity.screening_ensemble` fits and scores such recipes.

## Training with two geometry sources

For each of three seeds, two DimeNet++ runs start from the same reference
checkpoint and use the same eight-epoch training schedule, optimizer, and
exponential parameter averaging. The mixed-geometries run replaces the complete
PBEh-3c geometry with its corresponding GFN2-xTB geometry on 25% of training
draws. The control uses PBEh-3c throughout. Checkpoint selection uses only
PBEh-3c validation MAE. Each model sees one geometry per molecule at inference.

| Inference structure | Test molecules | Original | PBEh-3c-only fine-tuning | Mixed training |
| --- | --- | ---: | ---: | ---: |
| PBEh-3c | Main test, 6,732 | 10.29 | 10.28 | 10.28 |
| PBEh-3c | Additional tests, 2,920 | 15.00 | 14.95 | 14.93 |
| GFN2-xTB | Main test, 6,732 | 12.34 | 12.34 | 11.96 |
| GFN2-xTB | Additional tests, 2,920 | 16.12 | 16.02 | 15.81 |

With GFN2-xTB inference, mixed training reduces main-test MAE by 0.380 kJ/mol
relative to matched fine-tuning (paired 95% interval 0.342–0.421). The gain on
the additional test sets is 0.217 kJ/mol (0.169–0.267). On the main-test
tridentate cohort it is 0.617 kJ/mol (0.513–0.725). For the 703 main-test
molecules with the largest geometry-source differences, as defined by the
training-set 90th percentile of heavy-atom pair-distance changes, it is 0.842
kJ/mol (0.701–0.988).

The mixed model and its matched control have similar PBEh-3c results. The
main-test gain is 0.004 kJ/mol (−0.015 to 0.025). The geometry-source study holds
the architecture and the number of networks fixed.

## Files

- [Six-network recipe](ensemble_six.json)
- [Six-network metrics](ensemble_six_metrics.csv)
- [Equal-count comparison](same_count_metrics.csv)
- [Nine-network metrics](ensemble_nine_metrics.csv)
- [Three-network recipe for GFN2-xTB structures](ensemble_mixed_xtb.json)
- [Geometry-source metrics and paired intervals](geometry_comparison.csv)
- [Training configuration and checkpoint hashes](training_runs.json)
