EGNN source in `legacy/egnn/models/gcl.py`, `legacy/egnn/qm9/models.py`, and `legacy/egnn/qm9/utils.py`
was recovered from https://github.com/vgsatorras/egnn at commit
`3c079e7267dad0aa6443813ac1a12425c3717558`, as referenced by this repository.
The upstream MIT license is retained in `legacy/egnn/LICENSE`. Local changes provide
package imports, train-only normalization and a device-aware edge cache. The
upstream QM9 model fixes coordinates; it does not simulate physical relaxation.

The optional directional comparison uses PyTorch Geometric 2.6.1's DimeNet++
implementation (MIT), https://github.com/pyg-team/pytorch_geometric/tree/2.6.1.
It is initialized from scratch. The original TensorFlow DimeNet source and
license remain in `legacy/dimenet/`; the new comparison does not reuse old weights.
The optional binding-response model adapts the PyG DimeNet++ forward pass to
expose the atom features before the last output projection. The MIT terms for
this adaptation are provided in `lewis_acidity/PYG_LICENSE`.
The optional vector backbone calls PyG 2.6.1's ViSNet implementation. The
directional probe features are computed from its scalar and vector embeddings.

FIA49k target, geometry and released prediction data are by Lukas M. Sigmund
and collaborators, distributed under CC BY 4.0. Source DOIs:
https://doi.org/10.6084/m9.figshare.24635136.v1,
https://doi.org/10.6084/m9.figshare.24635157.v1,
https://doi.org/10.6084/m9.figshare.24635187.v1.
Use the attribution and scientific citation in the manuscript when reusing them.
Bulk files are downloaded with checksum verification, rather than copied into Git.
# Manuscript typography and compilation

`manuscript/rsc_official_article_template.tex` retains the Royal Society of
Chemistry author template and its original copyright notice. `rsc_review.sty`
adapts the article typography for this manuscript, omitting publisher logos and
placeholder production metadata. The official author-template guidance is at
https://www.rsc.org/publishing/publish-with-us/publish-a-journal-article/article-templates.

The JCIM source uses the ACS `achemso` class and bibliography support from the TeX
distribution, maintained at https://github.com/josephwright/achemso under LPPL
1.3c or later. The class is a compilation dependency rather than copied project
code. Tectonic 0.17.0 is used for the checked PDFs; local compiler/cache files
remain outside version control under `work/tex/`.

Figure 1 uses DM Sans by the DM Sans Project Authors under the SIL Open Font
License 1.1. Static Latin instances and the license are bundled in
`manuscript/figures/pipeline_fonts/`. The upstream source is at
https://github.com/google/fonts/tree/main/ofl/dmsans.
