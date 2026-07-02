# Result Summaries

This directory contains curated CSV summaries corresponding to the revised
manuscript tables, figures, and reviewer analyses.

- `main_no_bpf_balanced_accuracy_summary.csv`: primary official-test balanced
  accuracy summary without BPF over the fixed eight seeds.
- `main_no_bpf_metrics_per_run.csv`: per-seed official-test metrics without BPF
  for the retained dataset/backbone/method settings.
- `main_official_balanced_accuracy_summary.csv`: compatibility copy of the
  primary no-BPF official-test summary.
- `main_official_metrics_per_run.csv`: compatibility copy of the primary
  no-BPF per-seed official-test metrics.
- `fig5_main_results_summary.csv`: source data for the revised main-results
  figure.
- `fig6_component_ablation_summary.csv`,
  `fig6_component_ablation_by_setting.csv`, and
  `fig6_component_ablation_per_run.csv`: component analysis, including optional
  BPF.
- `bpf_fairness_comparison_summary.csv`, `affine_bpf_control_summary.csv`, and
  `affine_bpf_control_metrics_per_run.csv`: fairness controls for
  validation-fitted BPF-style adjustment.
- `graph_stability_pairwise.csv` and `graph_stability_edges.csv`:
  cross-backbone label-graph stability summaries.
- `training_time_summary.csv`, `gpu_cost_benchmark_seed23_summary.csv`,
  `gpu_cost_benchmark_seed23_combined.csv`, and
  `compute_cost_ratio_summary.csv`: computational-cost summaries.
- `clinical_effect_size_summary.csv`: malignant-group effect-size summary used
  to moderate clinical claims.
- `graph_sensitivity_seed8_summary.csv`: graph-source and graph-neighborhood sensitivity summary.
- `hparam_sensitivity_seed8_summary.csv`: SLGR hyperparameter sensitivity summary.
- `fig7_corrected_cases_seed23.csv`: qualitative corrected-case source table
  with repository-relative image paths.
- `fig8_subset_difficulty_summary.csv` and
  `fig8_subset_difficulty_per_run.csv`: subset-difficulty analysis.
- `SOURCE_DATA_INDEX.md`: short source-data index for the release.

These files contain aggregate metrics only. They do not include raw images, model checkpoints, or per-image predictions.
The scope is limited to ISIC 2019 and ISIC 2018 Task 3/HAM10000 benchmark
settings with EfficientNet-V2-S, ConvNeXt-Tiny, and ResNet50. Exploratory
extra-dataset experiments are intentionally excluded.
