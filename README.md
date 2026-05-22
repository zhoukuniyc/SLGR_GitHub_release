# SLGR Skin Lesion Classification

This repository contains the cleaned source code for the paper:

**Structured Label-Graph Regularization for Skin Lesion Classification**

SLGR adds label-space structure to skin lesion classification through two graph-aware training branches:

- **Graph-Soft**: graph-aware soft supervision.
- **Graph-Logit**: graph-structured logit consistency.
- **BPF**: a validation-fitted inference-time probability/branch adjustment used only for graph-method final reporting.

The release is intentionally lightweight. It includes source code, experiment configs, split definitions, and curated result summaries. It does **not** include raw ISIC images, official challenge labels, model checkpoints, training logs, or large intermediate outputs.

## Repository Layout

```text
configs/experiment/   Paper experiment configs for ISIC 2018/2019 and the retained backbones
data/splits/          Fixed train/validation split CSV files
docs/                 Leakage-control protocol notes
results/              Curated paper result summaries
scripts/              Training, evaluation, graph, BPF, and ablation entry points
src/                  Dataset, model, loss, metric, and training implementation
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The code expects a CUDA-capable PyTorch installation for full-scale reproduction.

## Data

Download ISIC 2018 and ISIC 2019 from the official ISIC challenge pages and place them under `data/raw/` as described in [data/README.md](data/README.md).

Raw images and official challenge files are excluded from this repository because of size and dataset redistribution constraints.

## Single Run Example

```bash
python3 scripts/train.py \
  --config configs/experiment/isic2019_efficientnet_v2_s_ce.yaml \
  --set train.seed=23

python3 scripts/evaluate.py \
  --config configs/experiment/isic2019_efficientnet_v2_s_ce.yaml \
  --mode official_test \
  --set train.seed=23
```

## Fixed Eight-Seed Matrix

```bash
python3 scripts/run_matrix.py \
  --datasets isic2019 isic2018 \
  --backbones efficientnet_v2_s convnext_tiny resnet50 \
  --methods ce label_smoothing_ce focal_ce class_balanced_ce graph_soft graph_logit slgr \
  --seeds 23 89 314 512 777 2025 4096 6666 \
  --experiment-tag-base slgr_random8_v1 \
  --output-dir outputs/aggregates/slgr_random8_v1
```

The matrix runner builds label graphs from validation confusion matrices only, fits BPF parameters on validation predictions only, and then applies the frozen parameters to held-out official-test predictions.

## Sensitivity Experiments

```bash
python3 scripts/run_graph_ablation.py \
  --seeds 23 89 314 512 777 2025 4096 6666 \
  --methods graph_soft graph_logit slgr

python3 scripts/run_hparam_sensitivity.py \
  --seeds 23 89 314 512 777 2025 4096 6666
```

The corresponding curated summaries are provided in [results/](results/).

## Leakage-Control Note

Official-test labels must not be used to select checkpoints, seeds, graph parameters, BPF parameters, thresholds, or fallback rules. The included protocol note is in [docs/NO_LEAKAGE_PROTOCOL.md](docs/NO_LEAKAGE_PROTOCOL.md).

## Citation

If you use this code, please cite the associated manuscript after publication.
