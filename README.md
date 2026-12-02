# Learning Directional Coordination Environments for Lewis Acidity Prediction

Simin Huang, Shenqi Zong, Han Chen, and Shaoguang Zhang · Tsinghua University

We predict gas-phase fluoride ion affinity (FIA) from a single free-acid
structure. Our method places virtual fluoride probes around the accepting atom,
encodes the local environment at each candidate position, and learns how much
each direction should contribute to the FIA estimate. Optimized adducts
supervise the direction weights during training. A prediction uses the free
acid and the index of its accepting atom.

![Overview of the adduct-guided virtual fluoride probe model](manuscript/figures/fluoride_probe_pipeline.png)

[Manuscript](manuscript/compiled/digital_discovery.pdf) ·
[Supporting information](manuscript/compiled/digital_discovery_si.pdf) ·
[Reproduction guide](docs/reproduction.md) ·
[Run records](reports/pocket/README.md)

## Quick start

Use Python 3.10 and run the commands from the repository root. The PyTorch
installation below is for CPU. Use the `/cu124` wheel index for CUDA 12.4.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[screening]'
bash scripts/install_directional.sh
```

Run the released direction-supervised ViSNet on an example free acid.

```bash
fia-predict --checkpoint checkpoints/screening/vector-norm-pose-s1.pt.gz \
  --xyz examples/geometries/P_3_YB005906_pbeh.xyz --center-index 0 \
  --output outputs/predictions.csv
```

The command writes FIA in kJ/mol and a provenance file. For your own molecule,
provide the free-acid XYZ in ångströms and the zero-based index of its accepting
atom. Use the [screening recipes](checkpoints/screening/README.md) for the
PBEh-3c and GFN2-xTB ensembles.

## Results on FIA49k

| Model | Free-acid geometry | Main-test MAE | Five additional tests, pooled MAE |
| --- | --- | ---: | ---: |
| Direction-supervised ViSNet | PBEh-3c | 11.26 | 15.28 |
| Six-network screening ensemble | PBEh-3c | 9.85 | 14.06 |
| Three-network screening ensemble | GFN2-xTB | 11.01 | 15.36 |

MAE is reported in kJ/mol against the DSD-BLYP reference. The supervised
ViSNet achieves a median direction error of **15.1°** on the 4,297 main-test
molecules with eligible alignments. See the
[ablation and screening results](reports/pocket/README.md) and
[chemical case analyses](reports/pocket/claim_evidence/README.md).

## Repository guide

| Task | Entry point |
| --- | --- |
| Understand the model | [Probe module](lewis_acidity/pocket.py), [ViSNet integration](lewis_acidity/vector_net.py), [adduct alignment](lewis_acidity/pocket_targets.py) |
| Train and evaluate | [Reproduction guide](docs/reproduction.md) |
| Use the frozen models | [Checkpoints and input geometries](checkpoints/screening/README.md) |
| Restore benchmark exports | [Versioned predictions and split manifests](artifacts/README.md) |
| Rebuild the paper | [LaTeX sources and figures](manuscript/README.md) |
| Run regression checks | `python -m pytest -q` in the [benchmark environment](requirements-benchmark.txt) |

## Citation and data

Use [CITATION.cff](CITATION.cff) for manuscript citation details. FIA49k
is provided by Sigmund et al. under CC BY 4.0. See the
[dataset paper](https://doi.org/10.1002/anie.202401084) and
[third-party notices](THIRD_PARTY.md) for source and license details.
