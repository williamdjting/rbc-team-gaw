// Numbers copied from the committed result files (not recomputed here):
//   Exp 32: experiments/32_exp_two_satellite_bc/RESULTS.md
//   Exp 39: experiments/39_exp_new_fire_only_bc/RESULTS.md (watch-list table)
window.EXPERIMENT_RESULTS = {
  exp32: {
    title: "Exp 32: next-door spread",
    subtitle: "Share of the 12,188 next-door fires in 2023 that each model caught",
    unit: "%",
    labels: ["Rule: fire yesterday", "General model", "Stacked model"],
    values: [0, 5.1, 12.5],
    note: "Total F1 2023: rule 0.626, general 0.625, stacked 0.629. The stacked model is the best of the three, but its F1 gain is small."
  },
  exp39: {
    title: "Exp 39: new-fire watch list",
    subtitle: "Share of new fires caught per Fire Centre per day, by list size (2023)",
    unit: "%",
    labelsX: ["Top 25", "Top 50", "Top 100", "Top 200"],
    series: [
      { name: "Reference (general model)", values: [5.9, 10.0, 15.6, 24.6] },
      { name: "Q_pop (CatBoost)", values: [6.3, 9.8, 15.6, 24.1] },
      { name: "Q_wce (CatBoost, weighted)", values: [6.6, 10.9, 17.8, 27.3] },
      { name: "Q_1to2 (CatBoost, 1:2)", values: [6.9, 10.8, 16.9, 25.5] },
      { name: "Q_focal (MLP, focal loss)", values: [7.4, 12.2, 19.5, 28.8] }
    ],
    note: "Even the best list flags about 1 in 70 cells on a real fire. No model's F1-optimal threshold flags any quiet cell."
  }
};
