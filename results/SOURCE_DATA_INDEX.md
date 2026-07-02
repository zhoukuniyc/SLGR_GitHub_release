# Source Data Index

Curated CSV files for the revised manuscript release.

- `main_no_bpf_balanced_accuracy_summary.csv`: primary official-test balanced accuracy results without BPF.
- `main_no_bpf_metrics_per_run.csv`: per-seed official-test metrics without BPF.
- `fig5_main_results_summary.csv`: source data for the main no-BPF result figure.
- `fig6_component_ablation_*.csv`: component and optional BPF analysis source data.
- `bpf_fairness_comparison_summary.csv` and `affine_bpf_control_*.csv`: validation-fitted BPF fairness controls.
- `graph_stability_pairwise.csv` and `graph_stability_edges.csv`: cross-backbone graph-stability analyses.
- `training_time_summary.csv`, `gpu_cost_benchmark_seed23_*.csv`, and `compute_cost_ratio_summary.csv`: computational-cost summaries.
- `clinical_effect_size_summary.csv`: malignant-group effect-size summary used to moderate clinical claims.
- `fig7_corrected_cases_seed23.csv`: qualitative corrected-case source table with repository-relative image paths.
- `fig8_subset_difficulty_*.csv`: subset-difficulty analysis source data.

Scope: ISIC 2019 and ISIC 2018 Task 3/HAM10000 benchmark settings only, with EfficientNet-V2-S, ConvNeXt-Tiny, and ResNet50. Exploratory extra-dataset experiments are intentionally excluded from this release.
