# Lewis Acidity Prediction

Predict gas-phase fluoride ion affinity (FIA) and the fluoride coordination
direction from a free Lewis acid. A ViSNet encoder scores virtual fluoride probes
around the accepting atom. Aligned fluoride adducts supervise the probe weights
during training.

## Quick start

From the repository root, use Python 3.10. The commands below install PyTorch
for CPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[screening]'
bash scripts/install_directional.sh

fia-predict --checkpoint checkpoints/screening/vector-norm-pose-s1.pt.gz \
  --xyz examples/geometries/P_3_YB005906_pbeh.xyz --center-index 0 \
  --direction --output outputs/predictions.csv
```

Use PBEh-3c free-acid coordinates in ångströms and the zero-based index of the
accepting atom. The CSV gives FIA in kJ/mol and a unit direction vector in the XYZ
coordinate frame. The direction is blank when no physical probe is available.

[Train and evaluate](docs/reproduction.md) · [Citation](CITATION.cff) · [Third-party notices](THIRD_PARTY.md)
