# SambVca 2.1 maps of two held-out Lewis acids

The topographic maps were calculated by the original SambVca 2.1 Fortran
program, compiled from the [official distribution](https://www.aocdweb.com/OMtools/sambvca2.1/download/download.html).
The compiled program reproduced the bundled Mn-salen-R450 top-surface grid
byte for byte and returned the bundled buried volume of 63.71574%.

SambVca calculated both maps from the released PBEh-3c free-acid coordinates.
The sphere is centered at B or P and has a radius of 3.5 Å. The grid spacing
is 0.10 Å. The acceptor and hydrogens are omitted from the occupancy
calculation. Radii come from the distributed example's standard table, which
includes the 1.17 scaling. Positive z points away from the bonded sulfur
atom and the nearest bonded carbon defines the positive x direction.
These choices make the frame independent of the model or adduct. The rotation
reported by SambVca was checked against the corresponding Cartesian basis.

Each contour shows the height z of the first occupied voxel encountered
looking from positive z, as in the [SambVca description](https://www.aocdweb.com/OMtools/sambvca2.1/help/help.html).
White regions have no occupied voxel along that column of the sphere.
The markers are projections at a common probe radius for each molecule.
The stated angular errors are computed in three dimensions. The axes,
shared color bar, vector contours and annotations are assembled in
Matplotlib. Molecule diagrams are drawn with RDKit.

- [SambVca figure PDF](sambvca_steric_maps.pdf)
- [SambVca values and axis metadata](sambvca_summary.csv)
- [Selected cases and FIA comparisons](../positive_cases.csv)

Each case directory preserves the input and native output. The rendering
script takes paths to the official executable and bundled
`Examples/Mn-salen-R450/Mn-salen-R450.inp`.

The relevant comparisons in the literature are
[Kirsch et al., Figure 8](https://doi.org/10.1002/chem.202403258) and
[Falivene et al.](https://doi.org/10.1021/acs.organomet.6b00371).
