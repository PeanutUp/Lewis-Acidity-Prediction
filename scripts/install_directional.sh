#!/usr/bin/env bash
set -euo pipefail

# Install extensions built for the active PyTorch runtime.
wheel_tag=$(python - <<'PY'
import torch

version = torch.__version__.split("+", 1)[0]
platform = "cpu" if torch.version.cuda is None else "cu" + torch.version.cuda.replace(".", "")
if torch.version.hip is not None:
    raise SystemExit("Install PyG extensions for your ROCm runtime manually.")
print(f"{version}+{platform}")
PY
)
python -m pip install torch-geometric==2.6.1
python -m pip install --only-binary=:all: torch-cluster torch-scatter torch-sparse \
  -f "https://data.pyg.org/whl/torch-${wheel_tag}.html"
