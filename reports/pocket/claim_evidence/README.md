# Directional coordination and FIA evidence

The direction comparisons cover 4,297 of the 6,732 official FIA49k main-test
molecules. The aligned PBEh-3c adducts of these molecules pass the archived
donor-frame filter. The FIA predictions joined to them come from the same
supervised ViSNet checkpoint. The full ensemble has a separate FIA estimate.

The two geometry-only rules rank the same discrete probe candidates. One
maximizes the distance to the nearest ligand nucleus. The other maximizes
the minimum gap between the virtual fluoride sphere and ligand atom van der
Waals spheres, using RDKit radii and all non-acceptor atoms. Both take the same
probe distance as the learned model. The archived nuclear-clearance result is
retained for the published diagnostics. A CPU recalculation reproduced its
median within 0.14°. Ties can select different angular candidates. The
`nearest_deg` column represents the closest candidate to the known adduct
direction, a check on the candidate set's angular coverage.

For the joint diagnostic, rates are descriptive and the 15° and 20 kJ/mol
cutoffs are exploratory. The analysis includes nine angle and FIA cutoff
combinations. Intervals are percentile intervals obtained by resampling
complete ligand-scaffold groups. The group labels come from the archived
scaffold manifest with ligand SMILES and molecule IDs used as fallbacks.

The input comparisons use frozen predictions of regressors with the same
training protocol. One receives a free-acid feature set and the optimized
adduct geometry and charge descriptors. The other receives the same
free-acid feature set and calculated PBEh-3c FIA. The cohort table compares
the models on matched molecules in the official and independent scaffold
partitions. The direction-regime table links the official test predictions
to the subset with aligned adducts.

- [Geometry-only controls](steric_direction_comparisons.csv)
- [Joint errors figure](joint_direction_fia_errors.pdf)
- [Chemical class counts by joint error region](joint_quadrant_composition.csv)
- [Sensitivity to angle and FIA cutoffs](piii_enrichment_threshold_sensitivity.csv)
- [Binding energy comparisons by receptor class and ligand denticity](binding_energy_increment_by_cohort.csv)
- [Binding energy comparisons for small direction errors](binding_energy_by_direction_regime.csv)

Run with `python -m scripts.analyze_direction_evidence` from the repository root.
