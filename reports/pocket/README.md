# Virtual fluoride probes for gas-phase FIA

The screening input is one free-acid XYZ geometry and the accepting atom index.
Virtual fluoride positions are constructed along nearby donor axes, their pair
normals and a direction opposing the mean of the donor unit vectors. Each
virtual position gathers ligand-atom features in radial shells. The model learns to weight the
resulting directions and to correct an ordinary molecular prediction. The
isotropic control retains the parameters and replaces the directional distances
by distances with the angular term removed. ViSNet also contributes projected
acceptor vector features along the candidate directions.

The auxiliary target is the direction of the added fluoride in an optimized
adduct after centering at the acceptor and aligning corresponding atoms. The
extended alignment emphasizes nearby heavy atoms. The donor alignment gives
greater weight to the closest atoms relative to their covalent radii. We check
element order against the archive and mask directions when alignment is poorly
conditioned, the weighted displacement exceeds 0.8 Å, or the fluoride lies
outside the reference 1–3 Å interval. The masks apply to direction supervision
and direction scoring. FIA is scored on the complete benchmark partitions.
During training, adduct labels enter only batches of training molecules.

## DimeNet++ with a shared warm start

All modifications start from the same archived DimeNet++ checkpoint and use the
same eight-epoch schedule. The matched DimeNet++ control uses the identical
optimization recipe from the geometry-source study. The test below has 6,732
molecules. MAE values are in kJ/mol.

| Model | Main-test FIA MAE |
| --- | ---: |
| Matched DimeNet++ | 10.935 |
| Isotropic shell control | 10.929 |
| Directional pocket | 10.942 |
| Pocket with extended-frame direction supervision | 10.937 |
| Pocket with donor-frame direction supervision | 10.916 |

Donor-aligned supervision improves FIA MAE by 0.018 kJ/mol versus matched
fine-tuning (paired 95% interval −0.012 to 0.049). The angle prediction is more
responsive to supervision. Among 4,297 direction-scored main-test molecules,
median angular deviation is 88.5° for the FIA-only attention scores, 70.8° for
the largest-clearance rule and 16.5° for the donor-supervised model. The
corresponding fractions within 45° are 6.8%, 30.4% and 59.7%. The supervised
median is 14.0° among 160 eligible P(III) cases and 21.0° among 1,217 eligible
tridentate cases.

The direction prediction refers to a relative position in the optimized adduct.
FIA measures the binding enthalpy across the free acid and adduct states.

## Training a vector model from scratch

The four ViSNet runs use the same random seed, partition, 48-epoch budget,
normalization and learning-rate schedule. The three pocket variants have
865,507 parameters. The standard ViSNet has 812,569. The normalized protocol
replaces an initial trial in which some unnormalized models produced
nonfinite training losses.

| Model | Main-test FIA MAE | Five additional tests, pooled MAE |
| --- | ---: | ---: |
| Standard ViSNet | 11.97 | 17.10 |
| Isotropic shell control | 11.67 | 16.96 |
| Directional pocket | 11.87 | 15.99 |
| Directional pocket with donor-frame supervision | 11.26 | 15.28 |

Adding direction supervision reduces MAE by 0.40 kJ/mol (95% interval
0.19–0.63) on the 6,732 main-test molecules and by 1.68 kJ/mol (1.23–2.11)
on the 2,920 pooled additional-test molecules relative to the same-size
isotropic control. Against the standard ViSNet, the main-test gain is
0.70 kJ/mol. The supervised model has median direction error of 15.1°
on the aligned main-test subset. These comparisons use one training seed.
The prior six-network PBEh-3c ensemble gives 10.01 kJ/mol on the main test
and 14.56 kJ/mol on the additional tests.

## Six-network PBEh-3c ensemble

To test whether the supervised vector model complements the current screening
ensemble, we replace one EGNN with the supervised ViSNet. The retained EGNNs
are the two with lower individual validation errors. Family weights are fit
on the validation predictions and selected by ligand-scaffold grouped
cross-validation. The inference structure and number of networks remain the
same. The new ensemble uses three DimeNet++ networks, two EGNNs, and one
direction-supervised ViSNet.

| Cohort | Previous ensemble MAE | New ensemble MAE | Paired gain (95% interval) |
| --- | ---: | ---: | ---: |
| Main test | 10.01 | 9.85 | 0.155 (0.095–0.216) |
| Five additional tests, pooled | 14.56 | 14.06 | 0.503 (0.366–0.643) |
| P(III) | 16.95 | 16.15 | 0.794 (0.297–1.286) |
| Tridentate | 13.39 | 13.22 | 0.171 (0.023–0.312) |

The main-test MAE decreases by 1.55% relative to the previous ensemble. The
absolute error changes establish the value of the combined prediction under this
comparison. The vector architecture study uses a single seed, so its
standalone result merits independent replication.

```bash
python scripts/restore_artifacts.py
python -m lewis_acidity.predict --ensemble checkpoints/screening/ensemble_pbeh.json \
  --xyz acid_pbeh.xyz --center-index 0 --output predictions.csv
```

## Geometry-source specialization

Each final xTB model starts from one of the three original DimeNet++
checkpoints. During fine-tuning it draws the GFN2-xTB geometry 80% of the time
and the PBEh-3c geometry 20% of the time. It uses ten epochs, a learning rate of
0.00025, an exponential parameter averaging factor of 0.997, and selection
by GFN2-xTB validation MAE. Inference takes a single GFN2-xTB free acid.

| GFN2-xTB inference, three networks | Original | Previous mixed training | xTB-specific fine-tuning |
| --- | ---: | ---: | ---: |
| Main test, 6,732 molecules | 12.34 | 11.96 | 11.01 |
| Tridentate, 1,875 molecules | 17.42 | 16.82 | 15.08 |
| Large geometry-source change, 703 molecules | 15.72 | 14.90 | 12.49 |
| P(III), 219 molecules | 18.13 | 17.99 | 17.82 |
| Additional tests, 2,920 molecules | 16.12 | 15.81 | 15.36 |

The paired main-test gain relative to the previous three-network mixed recipe
is 0.95 kJ/mol (95% interval 0.81–1.08). The tridentate gain is 1.74 kJ/mol
(1.40–2.10) and the gain in the large-change group is 2.41 kJ/mol
(1.85–2.99). The cutoff for large geometry-source change is the training
90th percentile of the heavy-atom pair-distance displacement between the two
free-acid geometries. The measured change concerns geometry source.

The xTB specialization changes the mixing fraction, checkpoint selection
geometry and fine-tuning schedule. Its directional-pocket pilot along the
same schedule gives 11.89 kJ/mol on the xTB test, alongside 11.84 for the
standard one-network pilot. We retain the standard network for the three-seed
xTB recipe. Applying these same specialized weights to PBEh-3c geometries
gives 10.48 kJ/mol MAE on the main test. The preceding mixed-geometry recipe
gives 10.28 kJ/mol on those inputs.

```bash
python -m lewis_acidity.predict --ensemble checkpoints/screening/ensemble_xtb.json \
  --xyz acid_xtb.xyz --center-index 0 --output predictions.csv
```

## Files

- [DimeNet++ FIA results](dimenet_metrics.csv)
- [DimeNet++ angle diagnostics](dimenet_donor_directions.csv)
- [Held-out angular distributions](adduct_direction.pdf)
- [ViSNet accuracy comparisons](vector_metrics.csv)
- [ViSNet training curves](vector_validation.pdf)
- [ViSNet direction diagnostics](vector_pose_directions.csv)
- [Matched six-network comparison](six_model_comparison.csv)
- [PBEh-3c ensemble recipe](ensemble_pbeh.json)
- [xTB ensemble metrics](xtb_ensemble_metrics.csv)
- [xTB single-network comparison](xtb_metrics.csv)
- [xTB model recipe](ensemble_xtb.json)
- [Training configuration and checkpoint hashes](training_runs.json)
