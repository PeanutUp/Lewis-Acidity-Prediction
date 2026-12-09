# Virtual Fluoride Probes for Lewis Acidity Prediction

Predict gas-phase fluoride ion affinity (FIA) and coordination direction from a
free Lewis acid. Virtual fluoride probes extend ViSNet, with aligned adducts
providing direction labels during training.

## Quick start

Run from the repository root with Python 3.10 and the CPU build of PyTorch.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
bash scripts/install_directional.sh

fia-predict --checkpoint checkpoints/screening/vector-norm-pose-s1.pt.gz \
  --xyz examples/geometries/P_3_YB005906_pbeh.xyz --center-index 0 \
  --direction --output outputs/predictions.csv
```

Supply PBEh-3c free-acid coordinates in ångströms and the zero-based acceptor
index. The CSV reports FIA in kJ/mol and a unit vector in the input frame when
a coordination direction is available.

[Train and evaluate](docs/reproduction.md) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY.md)
