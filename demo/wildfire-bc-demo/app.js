(function () {
  "use strict";

  var BOUNDARY = window.BC_BOUNDARY;
  var MANIFEST = window.CELL_MODELS || [];
  var SUMMARY = window.CELL_SUMMARY || {};
  var DEFAULT_MODEL = "exp32_stacked";
  var DAYS = 146;
  var START = new Date("2023-05-08T12:00:00");
  var PIXEL_MODE_BELOW = 4;   // draw single pixels when a hexagon is narrower than this many screen pixels

  // ---- DOM ----
  var $ = function (id) { return document.getElementById(id); };
  var els = {
    date: $("stat-date"), fires: $("stat-fires"), hits: $("stat-hits"),
    precision: $("stat-precision"), precisionSub: $("stat-precision-sub"), hitsLabel: $("stat-hits-label"),
    play: $("btn-play"), step: $("btn-step"), reset: $("btn-reset"),
    speed: $("speed"), scrub: $("scrub"), scrubLabel: $("scrub-label"),
    model: $("model"),
    showForecast: $("show-forecast"), showFires: $("show-fires"), showCentres: $("show-centres"),
    forecastToggle: $("forecast-toggle-label"), firesToggle: $("fires-toggle-label"),
    bars: $("bars"), metaModel: $("meta-model"), metaLabel: $("meta-label"),
    legendForecast: $("legend-forecast"), legendFires: $("legend-fires")
  };

  // ---- Map ----
  var map = L.map("map", { zoomSnap: 0.25, minZoom: 2, maxZoom: 14, worldCopyJump: true });
  var bcBounds = L.geoJSON(BOUNDARY).getBounds();
  map.fitBounds(bcBounds, { padding: [12, 12] });

  var ResetControl = L.Control.extend({
    options: { position: "topright" },
    onAdd: function () {
      var btn = L.DomUtil.create("button", "leaflet-bar reset-view");
      btn.type = "button";
      btn.textContent = "Reset to BC";
      btn.title = "Return to the BC view";
      L.DomEvent.disableClickPropagation(btn);
      L.DomEvent.on(btn, "click", function () { map.fitBounds(bcBounds, { padding: [12, 12] }); });
      return btn;
    }
  });
  map.addControl(new ResetControl());

  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 16,
    attribution: "Tiles &copy; Esri, Esri Canvas World Dark Gray"
  }).addTo(map);

  L.geoJSON(BOUNDARY, {
    style: { color: "#8fa3b8", weight: 1.2, fillOpacity: 0 },
    interactive: false
  }).addTo(map);

  var centreLayer = L.layerGroup();
  if (window.FIRE_CENTRES) {
    L.geoJSON(window.FIRE_CENTRES, {
      style: { color: "#f5c542", weight: 1.5, dashArray: "5 4", fillOpacity: 0, interactive: true },
      onEachFeature: function (feature, layer) {
        var name = feature.properties.name;
        layer.bindTooltip(name, { sticky: true, className: "cell-tip" });
        centreLayer.addLayer(layer);
        L.marker(layer.getBounds().getCenter(), {
          interactive: false,
          icon: L.divIcon({ className: "centre-label", html: name.replace(" Fire Centre", ""), iconSize: null })
        }).addTo(centreLayer);
      }
    });
  }

  // ---- Cell geometry (precomputed in build_cell_map_data.py) ----
  function bytes(b64) {
    var bin = atob(b64), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  var N = window.CELL_COUNT;
  var XY = new Float32Array(bytes(window.CELL_XY).buffer);       // centre x, y (Web Mercator, 0..1)
  var OFF = new Int16Array(bytes(window.CELL_CORNERS).buffer);   // 6 corners as offsets from the centre
  var UNIT = window.CELL_CORNER_UNIT;
  var HEX = window.CELL_HEX_SIZE;                                // median hexagon width (map units)

  var FORECAST_COLOUR = "rgba(255,159,28,0.9)";   // orange
  var FIRE_COLOUR = "rgba(255,45,45,0.95)";       // red

  // ---- Canvas layer ----
  var HexLayer = L.Layer.extend({
    onAdd: function (m) {
      this._map = m;
      this._canvas = L.DomUtil.create("canvas", "hex-canvas leaflet-zoom-hide");
      m.getPanes().overlayPane.appendChild(this._canvas);
      m.on("moveend zoomend resize", this.redraw, this);
      this.redraw();
    },
    onRemove: function (m) {
      m.off("moveend zoomend resize", this.redraw, this);
      this._canvas.remove();
    },
    setDay: function (day) { this._day = day; this.redraw(); },
    redraw: function () {
      // Coalesce: at most one draw per animation frame.
      if (this._pending) return;
      this._pending = true;
      var self = this;
      requestAnimationFrame(function () { self._pending = false; self._draw(); });
    },
    _draw: function () {
      var day = this._day, m = this._map;
      if (!day || !m) return;
      var t0 = performance.now();
      var size = m.getSize(), w = size.x, h = size.y;
      var cv = this._canvas;
      if (cv.width !== w) cv.width = w;
      if (cv.height !== h) cv.height = h;
      L.DomUtil.setPosition(cv, m.containerPointToLayerPoint([0, 0]));
      var ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, w, h);

      var scale = 256 * Math.pow(2, m.getZoom());
      var o = m.getPixelBounds().min, ox = o.x, oy = o.y;
      var hexPx = HEX * scale;
      var zoomedIn = hexPx >= PIXEL_MODE_BELOW;

      // Draw a list of cells: hexagons when zoomed in (shrunk by `size`), circles when zoomed out (radius `r`).
      var mark = function (list, colour, size, r) {
        if (!list || !list.length) return;
        ctx.beginPath();
        if (zoomedIn) {
          hexPaths(ctx, list, scale, ox, oy, size);
        } else {
          for (var n = 0; n < list.length; n++) {
            var j = list[n];
            var px = XY[2 * j] * scale - ox, py = XY[2 * j + 1] * scale - oy;
            if (px < -4 || py < -4 || px > w + 4 || py > h + 4) continue;
            ctx.moveTo(px + r, py);
            ctx.arc(px, py, r, 0, 2 * Math.PI);
          }
        }
        ctx.fillStyle = colour;
        ctx.fill();
      };
      // Forecast (orange) underneath, detections (red) on top and smaller,
      // so a correct forecast shows as red with an orange border.
      if (els.showForecast.checked) mark(day.top, FORECAST_COLOUR, 1, 3.2);
      if (els.showFires.checked) mark(day.det, FIRE_COLOUR, 0.55, 1.8);

      window.__lastDrawMs = Math.round(performance.now() - t0);
    }
  });

  function hexPaths(ctx, list, scale, ox, oy, size) {
    var k2 = UNIT * scale * (size || 1);
    for (var n = 0; n < list.length; n++) {
      var i = list[n];
      var cx = XY[2 * i] * scale - ox, cy = XY[2 * i + 1] * scale - oy, b = 12 * i;
      ctx.moveTo(cx + OFF[b] * k2, cy + OFF[b + 1] * k2);
      for (var k = 1; k < 6; k++) ctx.lineTo(cx + OFF[b + 2 * k] * k2, cy + OFF[b + 2 * k + 1] * k2);
      ctx.closePath();
    }
  }

  var hexLayer = new HexLayer().addTo(map);
  centreLayer.addTo(map);

  // ---- Day files: one per day, loaded on demand with a script tag ----
  var model = null, idx = 0, playing = false, timer = null, loading = {};

  function dayFile(key, d, done) {
    var store = (window.__DAYS = window.__DAYS || {})[key] || (window.__DAYS[key] = {});
    if (store[d] && store[d].ready) { done(store[d]); return; }
    var tag = key + "/" + d;
    if (loading[tag]) { loading[tag].push(done); return; }
    loading[tag] = [done];
    var s = document.createElement("script");
    s.src = "data/cells/" + key + "/d" + String(d).padStart(3, "0") + ".js?v=4";
    s.onload = function () {
      var raw = window.__DAYS[key][d];
      var entry = { ready: true, top: raw.top, det: raw.det };
      window.__DAYS[key][d] = entry;
      s.remove();
      var cbs = loading[tag]; delete loading[tag];
      cbs.forEach(function (f) { f(entry); });
    };
    s.onerror = function () { delete loading[tag]; els.metaModel.textContent = "Could not load day " + (d + 1) + "."; };
    document.body.appendChild(s);
  }

  function formatDate(i) {
    return new Date(START.getTime() + i * 86400000)
      .toLocaleDateString("en-CA", { weekday: "short", month: "short", day: "numeric", year: "numeric" });
  }
  function pct(x) { var v = 100 * x; return (v > 0 && v < 1 ? v.toFixed(2) : v.toFixed(1)) + "%"; }

  function renderStats(i) {
    var s = model.summary, fires = s.fires[i], hits = s.hits[i], cells = s.cells[i], flagged = s.flagged[i];
    els.date.textContent = formatDate(i);
    els.fires.textContent = fires.toLocaleString("en-CA");
    els.hits.textContent = hits.toLocaleString("en-CA") + " / " + flagged.toLocaleString("en-CA");
    els.precision.textContent = flagged ? pct(hits / flagged) : "–";
    els.precisionSub.textContent = (fires ? "Recall " + pct(hits / fires) + " · " : "") +
      (cells ? "random guess " + pct(fires / cells) : "");
    els.scrub.value = i;
    els.scrubLabel.textContent = "Day " + (i + 1) + " of " + DAYS + " · " + formatDate(i);
    Array.prototype.forEach.call(els.bars.children, function (b, j) {
      b.setAttribute("aria-current", j === i ? "true" : "false");
    });
  }

  var request = 0;
  function goTo(i, after) {
    idx = Math.max(0, Math.min(DAYS - 1, i));
    var mine = ++request, key = model.key, want = idx;
    renderStats(want);                      // stats come from the summary, so they update at once
    dayFile(key, want, function (day) {
      if (mine !== request || key !== model.key) return;   // a newer request replaced this one
      hexLayer.setDay(day);
      if (after) after();
    });
    if (want + 1 < DAYS) dayFile(key, want + 1, function () {});   // prefetch the next day
  }

  // Play waits for each day to load and draw before scheduling the next one, so nothing piles up.
  function step() {
    if (!playing) return;
    if (idx >= DAYS - 1) { pause(); return; }
    goTo(idx + 1, function () {
      if (!playing) return;
      timer = setTimeout(step, 1000 / parseFloat(els.speed.value));
    });
  }
  function play() {
    if (playing) return;
    playing = true;
    els.play.textContent = "❚❚ Pause";
    els.play.setAttribute("aria-label", "Pause");
    if (idx >= DAYS - 1) goTo(0, function () { timer = setTimeout(step, 1000 / parseFloat(els.speed.value)); });
    else step();
  }
  function pause() {
    playing = false;
    if (timer) { clearTimeout(timer); timer = null; }
    els.play.textContent = "▶ Play";
    els.play.setAttribute("aria-label", "Play");
  }

  function buildBars() {
    els.bars.innerHTML = "";
    var f = model.summary.fires, maxF = Math.max(1, Math.max.apply(null, f));
    var frag = document.createDocumentFragment();
    for (var i = 0; i < DAYS; i++) {
      var b = document.createElement("button");
      b.type = "button";
      b.title = formatDate(i) + ": " + f[i] + " detections";
      b.setAttribute("aria-label", b.title);
      b.style.height = Math.max(2, Math.round(100 * Math.sqrt(f[i] / maxF))) + "%";
      b.dataset.index = i;
      frag.appendChild(b);
    }
    els.bars.appendChild(frag);
    els.scrub.max = DAYS - 1;
  }
  els.bars.addEventListener("click", function (e) {
    var b = e.target.closest("button");
    if (b && b.dataset.index) { pause(); goTo(parseInt(b.dataset.index, 10)); }
  });

  function setModel(key) {
    pause();
    var info = MANIFEST.filter(function (m) { return m.key === key; })[0] || { key: key, label: key };
    var watch = key.indexOf("exp39") === 0;
    model = { key: key, label: info.label, summary: SUMMARY[key] };
    els.hitsLabel.textContent = watch
      ? "Watch-list cells (top 50 quiet per Fire Centre) with a new fire"
      : "Cells forecast fire (probability \u2265 0.311) with a detection";
    els.metaModel.textContent = info.label;
    els.metaLabel.textContent = watch
      ? "Quiet cells only. Hit = a new fire on that cell (S-NPP or NOAA-20 detection)"
      : "Every cell. Hit = a S-NPP or NOAA-20 detection that day";
    var forecastText = watch ? "Watch list: top 50 quiet cells per Fire Centre" : "Forecast fire (probability \u2265 0.311)";
    var firesText = watch ? "New fire recorded on a quiet cell" : "Detection recorded that day";
    els.legendForecast.textContent = forecastText;
    els.legendFires.textContent = firesText;
    els.forecastToggle.textContent = forecastText;
    els.firesToggle.textContent = firesText;
    buildBars();
    goTo(idx);
  }

  // ---- Wiring ----
  MANIFEST.forEach(function (m) {
    var o = document.createElement("option");
    o.value = m.key; o.textContent = m.label;
    els.model.appendChild(o);
  });
  els.model.addEventListener("change", function () { setModel(els.model.value); });
  els.play.addEventListener("click", function () { playing ? pause() : play(); });
  els.step.addEventListener("click", function () { pause(); goTo(idx + 1); });
  els.reset.addEventListener("click", function () { pause(); goTo(0); });
  els.speed.addEventListener("change", function () { if (playing) { pause(); play(); } });
  els.scrub.addEventListener("input", function () { pause(); goTo(parseInt(els.scrub.value, 10)); });
  els.showForecast.addEventListener("change", function () { hexLayer.redraw(); });
  els.showFires.addEventListener("change", function () { hexLayer.redraw(); });
  els.showCentres.addEventListener("change", function () {
    if (els.showCentres.checked) map.addLayer(centreLayer); else map.removeLayer(centreLayer);
  });
  document.addEventListener("keydown", function (e) {
    if (!model) return;
    if (e.target && /input|select|textarea|button/i.test(e.target.tagName)) return;
    if (e.target && e.target.closest && e.target.closest("#map")) return;
    if (e.code === "Space") { e.preventDefault(); playing ? pause() : play(); }
    if (e.code === "ArrowRight") { pause(); goTo(idx + 1); }
    if (e.code === "ArrowLeft") { pause(); goTo(idx - 1); }
  });

  els.model.value = DEFAULT_MODEL;
  setModel(DEFAULT_MODEL);
})();
