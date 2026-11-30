(function () {
  "use strict";

  var R = window.EXPERIMENT_RESULTS;
  if (!R || typeof Chart === "undefined") return;

  var css = getComputedStyle(document.documentElement);
  var text = css.getPropertyValue("--text").trim() || "#222";
  var muted = css.getPropertyValue("--muted").trim() || "#888";
  var grid = css.getPropertyValue("--border").trim() || "#ddd";
  var accent = css.getPropertyValue("--accent").trim() || "#ff7a1a";
  var palette = ["#8fa3b8", "#5c7a99", "#ffd166", "#ff7a1a", "#b10026"];

  Chart.defaults.color = muted;
  Chart.defaults.borderColor = grid;
  Chart.defaults.font.family = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif";

  function card(id, title, subtitle, note) {
    var host = document.getElementById(id);
    host.querySelector("h3").textContent = title;
    host.querySelector(".chart-sub").textContent = subtitle;
    host.querySelector(".chart-note").textContent = note;
    return host.querySelector("canvas");
  }

  // Experiment 32: bar chart of next-door fires caught
  var e32 = R.exp32;
  var c32 = card("chart-exp32", e32.title, e32.subtitle, e32.note);
  new Chart(c32, {
    type: "bar",
    data: {
      labels: e32.labels,
      datasets: [{
        label: "Next-door fires caught (%)",
        data: e32.values,
        backgroundColor: [palette[0], palette[1], accent],
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: function (ctx) { return ctx.parsed.y.toFixed(1) + "% caught"; } } }
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "% of next-door fires caught" }, ticks: { callback: function (v) { return v + "%"; } } },
        x: { grid: { display: false } }
      }
    }
  });

  // Experiment 39: line chart of watch-list catch rate by list size
  var e39 = R.exp39;
  var c39 = card("chart-exp39", e39.title, e39.subtitle, e39.note);
  var seriesColors = [palette[0], palette[1], palette[2], palette[3], palette[4]];
  new Chart(c39, {
    type: "line",
    data: {
      labels: e39.labelsX,
      datasets: e39.series.map(function (s, i) {
        var focal = i === e39.series.length - 1;
        return {
          label: s.name,
          data: s.values,
          borderColor: seriesColors[i],
          backgroundColor: seriesColors[i],
          borderWidth: focal ? 3 : 2,
          pointRadius: focal ? 4 : 3,
          tension: 0.25
        };
      })
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, color: text } },
        tooltip: { callbacks: { label: function (ctx) { return ctx.dataset.label + ": " + ctx.parsed.y.toFixed(1) + "%"; } } }
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "% of new fires caught" }, ticks: { callback: function (v) { return v + "%"; } } },
        x: { title: { display: true, text: "Watch list size, per Fire Centre per day" }, grid: { display: false } }
      }
    }
  });
})();
