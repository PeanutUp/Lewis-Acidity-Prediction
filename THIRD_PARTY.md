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
