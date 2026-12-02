# Fluoride directions and FIA sensitivity

These maps use the direction-supervised ViSNet checkpoint included in the
six-model screening ensemble. The checkpoint and geometry archive are verified
before plotting. Each prediction uses the PBEh-3c free acid and acceptor index.

## Reading the figures

The left panel projects the free-acid heavy atoms in a frame fixed by the acid
geometry. The central map unfolds the sphere around the acceptor. The background
is the distance from a virtual probe to the closest non-acceptor atom, including
hydrogen, in Å. The probe radius equals 1.22 times the sum of the acceptor and
fluoride covalent radii. Larger distances indicate a more open local geometry.
Purple markers show the model's discrete candidates. Their area increases with
the softmax weight. The purple ring marks the highest-weight candidate and the
teal star gives the direction from the aligned PBEh-3c adduct. The distinct
symbols for ranks one through four also appear on the right panel.

The right panel gives the signed predicted FIA after masking one candidate
minus the full predicted FIA. Masking renormalizes attention over the remaining
candidates and retains the acid structure and the atom representations.
The diagnostic measures model sensitivity. The background is a distance map.
Neither quantity has the interpretation of a reaction energy or an activation
barrier.

## Examples and main-test diagnostic

The boron and phosphorus cages are training illustrations. The phosphorus
cage fails the original donor-frame alignment criterion, so the plot shows
its free-acid map and model candidates without scoring a reference angle.

The arsenic macrocycle and P(III) heterocycle are the two held-out cases already
selected for the paper's structural analysis. For the arsenic example, the
highest-weight candidate is 0.7° from the aligned adduct and masking it lowers
the model's FIA by 26.4 kJ/mol. For the P(III) example, the direction error
is 10.2° and the full model still underestimates the reference FIA by
47.0 kJ/mol. The two highest weights on this molecule are nearly equal, while
masking them separately changes the prediction by −0.8 and −11.5 kJ/mol.

On the 6,732 official main-test molecules, removing the highest-weight
candidate changes the prediction by 2.74 kJ/mol on average in absolute value.
The corresponding values are 1.16 for the maximum-clearance candidate and
0.55 for a uniform random candidate. The increases in MAE are 0.31, 0.11 and
0.05 kJ/mol, respectively. The random result is the exact mean across possible
single-candidate deletions for each acid. The backbone and parameters are
frozen throughout. These figures characterize the fitted directional model.

## Files

- [Cage examples](direction_maps_cages.pdf)
- [Held-out examples](direction_maps_held_out.pdf)
- [Case-level results](direction_cases.csv)
- [Candidate weights, directions and sensitivities](candidate_directions.csv)
- [Main-test masking summary](masking_summary.csv)
- [Per-molecule masking results](test_masking.csv.gz)

Reproduce with `python -m scripts.plot_fluoride_directions --device cuda:0`
from the repository root.

## Positive held-out examples for the main text

The two examples in [Positive cases](positive_direction_cases.pdf) were selected
after evaluation to illustrate cases where direction prediction and FIA
prediction both improve. The starting pool contains all 4,297 scorable
official test acids. The filters require a supervised angular error of at most
15°, an angular error at least 25° smaller than the maximum-clearance rule,
an absolute FIA error at least 5 kJ/mol smaller than both same-size ViSNet
controls, and an increase of at least 1 kJ/mol in absolute error when the
highest-weight candidate is masked. Sixty-seven acids meet every filter. For
the figure we use the highest minimum improvement within B(III) and P(III)
among structures with at most 40 atoms, including hydrogen. The atom-count
limit keeps the diagrams legible.

The color scale is shared across the two cases and reports geometric clearance
at the probe radius. Both disks use a Lambert equal-area projection. The
display axis is set by the model direction, with azimuth fixed by a nearby
free-acid atom. The chosen view does not use the adduct. The star and the
maximum-clearance candidate are projected into the same frame. At the right,
each row compares absolute FIA error for the same molecule across the three
ViSNet runs. The directional control and supervised variant use the same
directional module. The third run replaces directional distances with the
isotropic representation. All use the same training seed and budget.

- [Selection pool and flags](positive_case_pool.csv)
- [Selected case values](positive_cases.csv)
- [PNG version](positive_direction_cases.png)

Reproduce with `python -m scripts.plot_positive_direction_cases --device cuda:0`
after producing the main-test masking table.
