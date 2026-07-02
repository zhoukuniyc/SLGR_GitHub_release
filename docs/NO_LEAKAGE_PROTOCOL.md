# No-Leakage Protocol

1. Train model weights only on the configured training split.
2. Build label graphs only from validation confusion generated inside `run_matrix.py`; never from official-test confusion.
3. The revised manuscript's primary results are reported without BPF. Optional
   BPF component/fairness analyses may be run only after the no-BPF prediction
   files have been fixed.
4. Fit optional BPF parameters only with `scripts/fit_bpf_adjustment.py`, which
   accepts split predictions with `true_idx` and refuses official-test fitting.
5. Apply fixed optional BPF parameters to official test with
   `scripts/apply_bpf_adjustment.py`.
6. Official-test ground truth may be supplied only for final metric computation after fixed predictions are written.
7. The default 8-seed protocol uses pre-declared random seeds: `23 89 314 512 777 2025 4096 6666`. These seeds must not be changed after inspecting split or official-test performance.

If a result used official-test labels to choose scale, bias, fallback rules, graph parameters, model checkpoint, seed, epoch, or threshold, it is not a valid final test result.
