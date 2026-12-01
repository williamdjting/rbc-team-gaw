# Experiment 40 results: 2024 holdout (scored once, frozen models)

**Answer.**
- **Both final models hold up on 2024.** 2024 was not used to train, tune or select these models; the models and
  thresholds are the ones chosen on 2018–2023.
- **About earlier 2024 use:** Experiments 25 and 33 scored *other* models on 2024 (Nov 11–12, 2026), so 2024 is not
  wholly untouched by the project. Nothing in the final models was changed after those runs looked at 2024.
- **Yes/no forecast:**
  - The stacked model beats the "fire yesterday" rule again: **F1 0.602 vs 0.598**.
  - The gain is significant: +0.001 to +0.008 (95% week bootstrap), the same size as on 2023.
- **Watch list:** the focal-loss MLP catches **14.1%** of new fires at top 50 per Fire Centre per day, against 11.3% for
  the previous best. That's +1.5 to +4.5 points, a larger gain than on 2023.

**Setup.**
- **Scored:** every 2024 cell-day, May 8 – Sep 30. That's 34.2M cell-days, with 27,080 fire cell-days (0.08%; 2023 had
  60,907).
- **Label:** v1 (S-NPP or NOAA-20, 1-day gaps filled).
- **2024 inputs:** built with the same code as 2018–2023:
  - Exp 25 `build()`;
  - Exp 31 `features()` for the fire-shape inputs;
  - Exp 32 `jump_grids()`.
- **Models:**
  - Exp 32 `label_v2/results_v1` (`nextdoor.cbm` → `stacked.cbm`), with BC-wide threshold 0.311 from 2022;
  - Exp 39 `Q_focal.pt`, with scaling from `experiments/final_models`.

## 1. Yes/no forecast (every cell-day of 2024)

| | "Fire yesterday" rule | Main model (no spread score) | **Stacked model** |
|---|---|---|---|
| F1 | 0.598 | 0.598 | **0.602** |
| Precision | 0.618 | 0.643 | 0.622 |
| Recall | 0.579 | 0.558 | 0.584 |

**Bootstrap** (ISO weeks, 2,000 resamples), 95% interval:

| Comparison | Interval |
|---|---|
| **Stacked − rule** | **+0.001 to +0.008** |
| Main − rule | −0.005 to +0.005 (a tie) |
| Stacked − main | +0.002 to +0.007 |

**By fire type:**

| Fire type (2024) | Fires | Share | Rule catches | Stacked catches |
|---|---|---|---|---|
| Already burning | 15,684 | 58% | 15,684 | 15,212 |
| Spread to a neighbour | 5,228 | 19% | 0 | **584** (1,683 flagged, 35% right) |
| Recent fire nearby | 3,074 | 11% | 0 | 6 |
| New fire in a quiet area | 3,094 | 11% | 0 | 0 |

**F1 by Fire Centre:**

| Fire Centre | Rule | Stacked |
|---|---|---|
| Cariboo | 0.369 | **0.401** |
| Coastal | 0.498 | 0.494 |
| Kamloops | 0.611 | **0.625** |
| Northwest | 0.598 | **0.606** |
| Prince George | 0.606 | **0.609** |
| Southeast | 0.570 | 0.570 |

## 2. New-fire watch list (quiet cells only)

- **Quiet cells:** no detection in the cell or its neighbours for 7 days.
- **2024:** 34.0M quiet cell-days, 3,094 new fires, base rate 0.009%.

**Share of new fires caught, top N per Fire Centre per day:**

| Model | AP | Top 25 | **Top 50** | Top 100 | Top 200 |
|---|---|---|---|---|---|
| Stacked (general yes/no model) | 0.005 | 5.4% | 8.4% | 13.1% | 18.9% |
| Previous best: stacked + jumps | 0.014 | 7.1% | 11.3% | 17.2% | 25.5% |
| **Focal-loss MLP (Exp 39)** | **0.020** | **8.7%** | **14.1%** | **21.5%** | **30.4%** |

- **Focal − previous best at top 50:** **+1.5 to +4.5 points** (95% week bootstrap).
- **Listed cells that burned (top 50):** 1.0% for the MLP vs 0.8% for the previous best. That's about 110× a random
  quiet cell.
- **BC-wide top 100 per day:** 2.9% are real new fires for the MLP vs 2.3% for the previous best.

## 2023 vs 2024

| | 2023 (model selection) | **2024 (holdout)** |
|---|---|---|
| Fire cell-days | 60,907 | 27,080 |
| Rule F1 | 0.626 | 0.598 |
| Stacked F1 | 0.631 | **0.602** |
| Stacked − rule (95%) | +0.002 to +0.008 | **+0.001 to +0.008** |
| Spread fires caught by stacked | 1,589 / 12,188 (13%) | 584 / 5,228 (11%) |
| Watch list top 50: previous best → MLP | 10.0% → 12.2% | **11.3% → 14.1%** |
| MLP − previous best (95%) | +1.0 to +3.3 | **+1.5 to +4.5** |

## Reading
- **The 2023 conclusions replicate on a year not used to train, tune or select these models.** F1 is lower for every method, rule included,
  because 2024 had fewer fires and more short-lived ones. The gap over the rule stays the same.
- **The gain comes from spread.** The main model without the spread score only ties the rule.
- **New fires stay a ranking problem.** The threshold flags no quiet cell, but the dedicated MLP ranks them better
  than any general model.

## Caveats
- One seed per model.
- Fire types are approximate (based on yesterday's detections).
- The new-fire groups (ignition / jump / other) weren't split for 2024, because that needs the BCWS incident join.
