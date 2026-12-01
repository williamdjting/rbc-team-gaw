# Next-day wildfire hotspot forecasting for British Columbia

An RBC Borealis GAW project. Each evening, using only satellite fire detections and lightning up to that day, we
forecast which ~5 km² hexagons across British Columbia will have a satellite-detected fire tomorrow. We also rank
quiet hexagons where a new fire is most likely to appear.

## Results (2024 holdout)

- **Holdout year:** 2024 was not used to train, tune or select the final models.
- **How it was scored:** once, on every hexagon-day of the 2024 season (34.2M hexagon-days, 27,080 with fire).
  The test set was not sampled.

**1. Yes/no forecast: will this hexagon have fire tomorrow?**

| | "Fire yesterday" rule | Stacked model |
|---|---|---|
| F1 | 0.598 | **0.602** (+0.001 to +0.008, 95% week bootstrap) |
| Fire spreading to a neighbouring hexagon caught | 0 of 5,228 | **584** |

**2. New-fire watch list: which quiet hexagons should we watch?**

| Hexagons listed per Fire Centre per day | Previous best | Focal-loss MLP |
|---|---|---|
| 50 | 11.3% of new fires | **14.1%** (+1.5 to +4.5 points) |
| 200 | 25.5% | **30.4%** |

- **Where the gain comes from:** the stacked model is the only model to beat the persistence rule significantly, on
  both 2023 and 2024, because it catches fire spreading into neighbouring hexagons.
- **New fires in quiet areas:** never confident enough for a yes/no alert, so they're served as a ranked watch list.
- **Full results:** [Experiment 40](experiments/40_exp_holdout_2024_bc/RESULTS.md) (2024) and
  [Experiment 32](experiments/32_exp_two_satellite_bc/jumps/RESULTS.md) (2023).

## How it works

- **Grid:** H3 resolution-7 hexagons, about 5.2 km² each and about 2.4 km between neighbours. That's 231,192
  hexagons across the six BC Fire Centres. Season: May 8 – Sep 30.
- **Label:** a hexagon has fire on day t if VIIRS (S-NPP or NOAA-20, NASA FIRMS) detects a hotspot there, with 1-day
  gaps between detections filled. This is recorded hotspot activity, not a verified ignition.
- **Inputs (day t−1 or earlier only):**
  - 21 inputs from fire history (counts, intensity, neighbours, days since last detection) and CanCPLD lightning;
  - 8 fire-shape inputs for the spread model;
  - 8 jump inputs (fires up to about 24 km away) for the watch list.
- **Stacked forecast:**
  1. A spread model (CatBoost) scores hexagons next to a burning one.
  2. That score is a 22nd input to the main CatBoost.
  3. The forecast is yes if the probability is ≥ 0.311, one BC-wide threshold chosen on 2022.
- **Watch list:** an MLP trained only on quiet hexagons, with focal loss for the extreme imbalance (base rate about
  0.01%).
- **Years:**

  | Years | Used for |
  |---|---|
  | 2018–2021 | Training |
  | 2022 | Thresholds |
  | 2023 | Comparing models (validation) |
  | 2024 | Holdout |

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Using the final models** (see [experiments/final_models/README.md](experiments/final_models/README.md)):

```python
import sys; sys.path.insert(0, 'experiments/final_models')
from load_models import forecast, watch_score
df['fire_tomorrow'] = forecast(df)                  # df holds the input columns, one row per hexagon-day
quiet = df[df.quiet_stratum == 1]
quiet['watch'] = watch_score(quiet)                 # rank within each Fire Centre and day
```

## Tests

`tests/` (17 tests):

| File | What it checks |
|---|---|
| `test_label_and_leakage.py` | A tiny made-up grid shows that a fire or lightning strike on day d first appears as an input for day d+1, never day d. Also checks the 1-day gap fill and the rolling windows. No data needed |
| `test_final_models.py` | The final models load, use the documented inputs and threshold, and behave sensibly (burning > quiet; spread score only used next to a fire). No data needed |
| `test_reproduce_results.py` | Recomputes the reported 2022 threshold, 2023 and 2024 F1 and the 2024 watch list from saved scores, and checks the real 2024 table for leakage. Skipped when the local data isn't present |

## Reproducing the final models

The raw and derived data are not in the repository because of their size; see [docs/data-guide.md](docs/data-guide.md)
for sources. In order:

1. **FIRMS detections to H3:** `experiments/firms_summer_2018_2024/`. NOAA-20 comes from a FIRMS archive order.
2. **Two-satellite input table, 2018–2023:** `experiments/32_exp_two_satellite_bc/build_pair_table.py`. It uses
   Exp 25's `build()` and lightning from `data/cancpld_lightning/`.
3. **Fire-shape inputs:** `experiments/31_exp_spread_features_bc/run_experiment.py <root> features`.
4. **Stacked forecast:** `experiments/32_exp_two_satellite_bc/label_v2/run_label.py <root> v1`. Then
   `jumps/run_jumps.py` and `jumps/tune.py` give the jump models and the BC-wide threshold.
5. **Watch-list MLP:** `experiments/39_exp_new_fire_only_bc/run_experiment.py`. Then
   `experiments/final_models/rebuild_mlp_scaling.py`.
6. **2024 holdout:** `experiments/40_exp_holdout_2024_bc/run_experiment.py`.

## Repository layout

```text
experiments/
  final_models/                   the two final models, loader, README
  01-04                           persistence rule, first learned baselines, GNN
  05-09, 13-24                    CatBoost / TabPFN / neural models, labels, weather and static layers, diagnostics
  10-12, 16, 34-37                new-fire and ignition studies (BCWS incidents, lightning)
  25-28                           S-NPP + lightning model, lightning ablation, quiet-cell watch list
  30-32                           ERA5 weather, spread features, two-satellite rebuild (final forecast)
  33, 40                          2024 holdout evaluations
  38                              CanadaFireSat-style evaluation protocol
  39                              new-fire-only model with imbalance handling (final watch list)
  model_overview.md               data, labelling, features and results by fire type
  Week*_GAW*.html                 weekly presentation decks
docs/                             design, data guide, roadmap, weekly notes
scripts/                          data download and static-layer builders
notebooks/                        early data exploration
tests/                            test suite
william/                          team member's working folder (TabPFN, BCWS weather joins)
```

Each experiment folder has a README (what and how to run) and a RESULTS file.

**What didn't help:**
- ERA5 weather and soil moisture (too coarse, and year-specific);
- terrain, land cover and day-before wind;
- a model for fires that stop;
- extending the label with BCWS perimeters.

The details and reasons are in [docs/final-experiments-summary.md](docs/final-experiments-summary.md) and
[experiments/model_overview.md](experiments/model_overview.md).

## Limitations

- **Label:** the target is satellite-detected hotspot activity. Clouds, smoke and overpass timing cause missed
  detections, so "no detection" isn't confirmed absence of fire.
- **Mostly persistence:** about 60% of fire hexagons were already burning the day before. The rule catches those, so
  gains come from spread, which is small in absolute F1.
- **New fires:** these stay a ranking problem. Even the best list is right about 1 time in 70–100.
- **Uncertainty:** one random seed per model. Intervals come from resampling whole weeks.
- **2024:** Experiments 25 and 33 scored other models on 2024 before Experiment 40, so 2024 isn't wholly untouched by
  the project. The final models weren't changed after those runs.

## Data sources

- **Fire detections:** NASA FIRMS VIIRS S-NPP and NOAA-20.
- **Lightning:** CanCPLD cloud-to-ground lightning.
- **Weather (tested, not in the final models):** ERA5 / ERA5-Land (Copernicus) and BC Wildfire Service weather
  stations.
- **Fire records:** BCWS fire incidents and perimeters (BC Data Catalogue).
- **Static layers:** Copernicus GLO-90 DEM and ESA WorldCover.

Each source stays under its provider's terms. The code is under the [MIT licence](LICENSE).
