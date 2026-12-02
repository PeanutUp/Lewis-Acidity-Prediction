# Third-party code, data and typography

The fixed-coordinate EGNN comparison in `lewis_acidity/model.py` follows
Satorras et al., https://github.com/vgsatorras/egnn. The DimeNet++ and ViSNet
backbones use PyTorch Geometric 2.6.1 (MIT),
https://github.com/pyg-team/pytorch_geometric/tree/2.6.1. The DimeNet++
binding-response implementation adapts parts of the PyG forward pass.
Its notice is retained in `lewis_acidity/PYG_LICENSE`.

FIA49k target, geometry and released prediction data are by Lukas M. Sigmund
and collaborators, distributed under CC BY 4.0. Source DOIs:
https://doi.org/10.6084/m9.figshare.24635136.v1,
https://doi.org/10.6084/m9.figshare.24635157.v1,
https://doi.org/10.6084/m9.figshare.24635187.v1.
Use the attribution and scientific citation in the manuscript when reusing them.
Bulk files are downloaded with checksum verification, rather than copied into Git.
## Manuscript typography and compilation

`manuscript/rsc_review.sty` adapts the Royal Society of Chemistry article
author template (copyright Royal Society of Chemistry, 2016). The official
author-template guidance is at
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
