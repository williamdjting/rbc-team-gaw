# Experiment 40: 2024 holdout for the final models

Scores the two final models (`experiments/final_models`) once on every 2024 hexagon-day. Nothing is trained or tuned.

- **Yes/no forecast:** the stacked CatBoost from Exp 32 (`label_v2/results_v1`), with BC-wide threshold 0.311 from
  2022.
- **Watch list:** the focal-loss MLP from Exp 39.
- **2024 inputs:** built with the same code as earlier years:
  - two-satellite table (Exp 25 `build()`) → `data/pair_lightning_h3r7/evaluation/2024/`;
  - fire-shape inputs (Exp 31 `features()`) → `data/spread_pair_h3r7/*_2024.parquet`;
  - jump inputs (Exp 32 `jump_grids()`).

```
python experiments/40_exp_holdout_2024_bc/run_experiment.py <repo root>
```

- **Runtime:** about 10 minutes once the inputs exist; about 40 minutes the first time.
- **Outputs:**
  - `results/metrics.json`;
  - `results/scores_*_2024.parquet` (git-ignored).
- **Results:** see [RESULTS.md](RESULTS.md).
