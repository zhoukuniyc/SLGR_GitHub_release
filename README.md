# Graph-Structured Label Consistency Learning for Skin Lesion Classification

This repository contains the cleaned source code and curated result summaries
for the paper **Graph-Structured Label Consistency Learning for Skin Lesion
Classification**.

## Manuscript Alignment

- **Primary method:** Structured Label-Graph Regularization (SLGR), the joint
  Graph-Soft and Graph-Logit training objective.
- **Primary results:** the direct outputs of the graph-trained models, reported
  without Branch-Preserving Fusion (BPF).
- **Auxiliary analysis:** BPF is a validation-fitted inference-time adjustment
  evaluated separately in the manuscript appendix. It is not part of the SLGR
  training objective or the primary reported results.

SLGR adds label-space structure to skin lesion classification through two graph-aware training branches:

- **Graph-Soft**: graph-aware soft supervision.
- **Graph-Logit**: graph-structured logit consistency.
- **BPF**: an optional auxiliary inference-time component analysis.

The release is intentionally lightweight. It includes source code, experiment configs, split definitions, and curated result summaries. It does **not** include raw ISIC images, official challenge labels, model checkpoints, training logs, large intermediate outputs, or exploratory extra-dataset experiments.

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

Download ISIC 2019 and the ISIC 2018 Task 3/HAM10000 benchmark files from the
official challenge pages and place them under `data/raw/` as described in
[data/README.md](data/README.md).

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
  --skip-final-bpf \
  --output-dir outputs/aggregates/slgr_random8_v1
```

The matrix runner builds label graphs from validation confusion matrices only.
With `--skip-final-bpf`, it reproduces the revised manuscript's primary no-BPF
comparison. To reproduce the optional BPF component analysis, rerun without
`--skip-final-bpf`; BPF parameters are fitted on validation predictions only and
then frozen before held-out official-test evaluation. Outputs from that optional
run should be interpreted as auxiliary BPF analysis rather than primary SLGR
results.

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
