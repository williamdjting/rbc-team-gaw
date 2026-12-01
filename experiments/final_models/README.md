# Final models (BC next-day wildfire forecast, H3 res-7)

*Prepared November 29, 2026.*
- **Label:** v1 (S-NPP or NOAA-20 detection, 1-day gaps filled).
- **Training years:** 2018–2021; thresholds tuned on 2022; the table below is on 2023 (model selection).
- **2024:** holdout, scored once with these frozen models in Experiment 40 (F1 0.602 vs 0.598 for the rule; watch list 14.1% at top 50).

Two models do two jobs:

| Folder | Job | Model | 2023 result |
|---|---|---|---|
| `forecast_stacked/` | Yes/no: will this hexagon have fire tomorrow? | Stacked CatBoost | **F1 0.631** (P 0.644, R 0.618) vs 0.626 for the "fire yesterday" rule |
| `watch_list_focal_mlp/` | Rank quiet hexagons for a new-fire watch list | MLP with focal loss | **12.2%** of new fires in the top 50 per Fire Centre per day (previous best 10.0%) |

## 1. Yes/no forecast: `forecast_stacked/`

A chain of two CatBoost models, then one cut-off:

1. **`nextdoor.cbm`: the spread model.**
   - **Rows:** only hexagons with no detection yesterday but a burning neighbour (`local_count_1d == 0` and
     `neighbour_count_1d > 0`).
   - **Inputs:** 29 = the 21 base inputs + 8 fire-shape inputs (`sp_*`).
   - **Output:** `nd_score`. Every other hexagon gets `nd_score = NaN`.
2. **`stacked.cbm`: the main model.**
   - **Inputs:** 22 = the 21 base inputs + `nd_score`.
   - **Output:** the probability of fire tomorrow.
3. **Forecast:** yes if that probability is **≥ 0.311**. This is one BC-wide threshold, chosen on 2022 to maximise F1.

`main.cbm` is the same main model without `nd_score` (21 inputs, F1 0.626). It's included for comparison only.

**21 base inputs** (fire history + lightning, all from day t−1 or earlier):
- `local_count_1d`, `local_count_3d`, `local_count_7d`
- `neighbour_count_1d`, `neighbour_count_3d`, `neighbour_count_7d`
- `frp_sum_1d`, `frp_sum_7d`, `frp_max_1d`
- `night_count_1d`, `active_days_7d`, `disk1_active_days_7d`
- `days_since_detection`, `history_left_censored`, `quiet_stratum`
- `ltg_cell_1d`, `ltg_3x3_1d`, `ltg_3x3_3d`, `ltg_9x9_1d`, `ltg_9x9_3d`, `ltg_days_since_3x3`

**8 fire-shape inputs** (spread model only):
- `sp_burn_nb`, `sp_new_nb`, `sp_frp_nb`
- `sp_size5`, `sp_growth5`, `sp_cos_growth`
- `sp_burned_15d`, `sp_n20_burn_nb`

**Where the inputs come from:**
- Base inputs: `data/pair_lightning_h3r7/` (the two-satellite table).
- Fire-shape inputs: `data/spread_pair_h3r7/`, built by `experiments/31_exp_spread_features_bc/run_experiment.py`.

**Training:**
- **Script:** `experiments/32_exp_two_satellite_bc/label_v2/run_label.py v1`. The folder is called `label_v2` because it
  ran both labels; v1 is the current label.
- **Threshold:** `jumps/tune.py`.
- **Results:** `jumps/RESULTS.md`.

## 2. New-fire watch list: `watch_list_focal_mlp/`

- **Rows:** quiet hexagons only (no detection in the hexagon or its neighbours for 7 days).
- **Output:** a ranking score. Sort each Fire Centre's quiet hexagons by score each day and list the top N.
- **No yes/no threshold:** no quiet hexagon is ever confident enough. Even the top-50 list is right about 1 time in 70.
- **Inputs:** 29 = the 21 base inputs + 8 jump inputs (distance to, size of and intensity of fires up to about 24 km):
  - `jp_dist1`, `jp_dist3`
  - `jp_n3`, `jp_n5`, `jp_n8`
  - `jp_g5`, `jp_g8`, `jp_frp5`
- **Jump inputs:** computed by `jump_grids()` / `gather()` in `experiments/32_exp_two_satellite_bc/jumps/run_jumps.py`.

**Files:**
- **`Q_focal.pt`:** PyTorch weights.
  - Network: 58 → 256 → 256 → 128 → 1, SiLU activations, dropout 0.1.
  - The 58 inputs are the 29 scaled inputs plus 29 "was missing" flags.
- **`scaling.json`:** the input scaling the network expects.
  - `log1p` on heavy-tailed inputs, then `(x − mean) / sd`, with missing values set to 0.
  - Fitted on the 2018–2021 quiet training rows.
  - Exp 39 didn't save it, so it was rebuilt by `rebuild_mlp_scaling.py`. That script also checks that it reproduces
    Exp 39's saved 2023 scores.

**Training:** `experiments/39_exp_new_fire_only_bc/run_experiment.py`. Results are in that folder's `RESULTS.md`.

## Loading

See `load_models.py`. Python with `catboost`, `torch`, `numpy` and `pandas`.
