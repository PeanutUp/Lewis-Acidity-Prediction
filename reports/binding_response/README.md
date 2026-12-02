# Binding response and selective FIA refinement

## Research finding

Free-acid structures predict parts of the fluoride-adduct geometry. Calculated
binding energetics add considerably more information to FIA prediction than the
geometric and charge descriptors tested here. Predicted binding responses help
decide which molecules to send to quantum refinement at a fixed budget.

**Manuscript claim.** Predicted fluoride-binding responses improve molecular
selection for quantum refinement at a fixed FIA calculation budget.

On the official FIA49k test set, the acid-only DimeNet++ ensemble gives
10.29 kJ/mol MAE. Refining 2,693 of 6,732 molecules with the response-based policy
gives 6.15 kJ/mol. The same-size policy using only chemical metadata and the
initial predictions gives 6.34 kJ/mol. The improvement from adding predicted
responses is 0.19 kJ/mol, with a 95% interval of 0.04–0.35 kJ/mol after adjustment
for the four evaluated budgets. The narrower 5%, 10%, and 20% budgets have
positive point estimates and intervals that include zero. The independent
scaffold split has a directionally consistent 40% result, with a wider interval.

## DimeNet++ extension

The accepting atom and whole-molecule representations feed a binding-response
head. The head learns heavy-atom and local-shell distance changes, the
acceptor–fluoride distance, and PBEh-3c gas-phase FIA. Its predictions enter a
learned correction to the standard DimeNet++ output. A second variant also gates
the DimeNet++ directional messages by each edge endpoint's distance from the
accepting atom. Adduct-derived supervision is added to training molecules by ID.
Inference for both variants uses a free-acid XYZ structure and its acceptor index.

The three-seed warm-start comparison uses the same network capacity and training
schedule for the supervision arms. The original DimeNet++ ensemble is included
as the direct prediction reference. Results are in kJ/mol.

| Free-acid predictor | Validation | Official test | P(III) test |
| --- | ---: | ---: | ---: |
| Original DimeNet++ | 9.74 | 10.29 | 17.48 |
| Response architecture, FIA supervision | 9.77 | 10.33 | 17.54 |
| Response architecture, geometric supervision | 9.78 | 10.35 | 17.39 |
| Response architecture, geometry and energy supervision | 9.73 | 10.32 | 17.33 |

At equal capacity, adding both types of binding labels reduces official-test MAE
by 0.010 kJ/mol overall (95% interval −0.025 to 0.047) and by 0.212 kJ/mol for
P(III) (−0.030 to 0.444). Use the response features for selection and retain the
original DimeNet++ ensemble for direct FIA prediction under this benchmark.
The geometric prediction itself is informative. The combined head predicts the
acceptor–fluoride distance with a 0.0157 Å MAE on the official test, compared
with 0.0235 Å for training medians conditioned on center class and denticity.
For P(III), these errors are 0.0383 and 0.0600 Å.

The center-conditioned message and energy-only warm-start pilots use one seed.
The separate scaffold experiment trains the center-conditioned model from random
initialization for 32 epochs, with and without auxiliary supervision. Its
checkpoints are selected by validation MAE on that partition. On the 6,227
scaffold test molecules, the FIA-only control has an MAE of 12.86 kJ/mol and the
joint model has an MAE of 13.17 kJ/mol. The paired interval for the gain with
joint supervision is −0.63 to 0.03 kJ/mol.

## Information in the calculated adduct

The observed-input controls hold the tabular regressor and underlying acid
features fixed. On the official P(III) test group, MAE is 26.20 kJ/mol for acid
inputs, 22.54 with geometric and charge descriptors of the adduct, and 4.70 with
calculated PBEh-3c binding energy. On the independent scaffold split, the
corresponding values are 28.91, 23.48, and 5.62. The charge descriptors are the
change in the center's Löwdin charge and the adduct fluoride's Löwdin charge.
The ablations quantify the predictive information in these descriptors.
Attribution of the P(III) errors to a mechanism would require a decomposition
of the energetics.

The archived main-test comparisons also distinguish rigidity from prediction
difficulty. Across the 17 central classes containing both mono- and tridentate
acids, the adjusted tridentate contrast is −0.60 Å for heavy-atom pair-distance
displacement and +2.20 kJ/mol for DimeNet++ absolute error, conditional on central
class, atom count and reference FIA. The adjusted difference in gain over the
connectivity predictor is +0.36 kJ/mol (95% interval −0.50 to 1.18). The released
connectivity predictor and DimeNet++ differ in architecture and inputs.

## Selective refinement

The ranking model is fit to the reduction in absolute error from switching to
the existing PBEh-3c-based refinement on validation molecules. At test time it
ranks molecules by estimated benefit from refinement. Ranking inputs are
chemical metadata, initial FIA predictions and ensemble disagreement, with
learned binding responses added in the matched comparison. Only the chosen
molecules use the precomputed quantum-assisted result.

| Fraction refined | Random (expected) | Ensemble disagreement | Free-acid features | Added binding responses |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 9.94 | 9.50 | 9.51 | 9.42 |
| 10% | 9.59 | 9.00 | 8.81 | 8.74 |
| 20% | 8.89 | 8.05 | 7.79 | 7.71 |
| 40% | 7.49 | 6.54 | 6.34 | 6.15 |

At 20% on the official test, the response-based policy selects 133 of the
219 P(III) acids and reduces P(III) MAE from 17.48 to 7.42 kJ/mol. The independent
scaffold routing benchmark uses a separately trained radial screening ensemble,
a response model trained on the scaffold partition and the corresponding
scaffold-specific quantum-assisted predictor. At 40%, the full-set MAE is 7.14
without response features and 6.98 with them. Its adjusted interval for the gain
is −0.10 to 0.43 kJ/mol.

These are retrospective prediction experiments using released FIA49k
calculations. The calculation budget counts the molecules sent to refinement.
Uncertainty intervals use paired bootstrap resampling of ligand-scaffold
groups for the fitted models. The budget
comparisons also report a simultaneous interval over the four budgets.

## Files

- [Architecture and training commands](../../README.md#dimenet-with-binding-response-supervision)
- [Official prediction metrics](official_test_metrics.csv)
- [Official response metrics](official_test_responses.csv)
- [Single-seed architecture pilots](pilots_test_metrics.csv)
- [Independent scaffold prediction metrics](scaffold_test_metrics.csv)
- [Official routing table](official_test_routing.csv)
- [Scaffold routing table](scaffold_test_routing.csv)
- [Observed adduct input comparison](observed_binding_inputs.pdf)
- [Fixed-budget refinement figure](selective_refinement.pdf)
- [Training runs and checkpoint hashes](run_manifest.json)
