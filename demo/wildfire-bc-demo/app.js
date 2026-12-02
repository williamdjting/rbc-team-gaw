(function () {
  "use strict";

  // ---- Data loaded by script tags in index.html ----
  var BOUNDARY = window.BC_BOUNDARY;
  var SUMMARY = window.CELL_SUMMARY || {};
  var COMMUNITIES = (window.COMMUNITIES || []).map(function (c) { return { name: c[0], lat: c[1], lng: c[2] }; });
  var FIRES_KEY = "exp32_stacked";       // every detection (all cells) comes from the Exp 32 day files
  var DAYS = 146;
  var START = new Date("2023-05-08T12:00:00");
  var DEFAULT_DAY = 102;                 // 18 Aug 2023, a busy fire day
  var DEFAULT_PLACE = "Kamloops";
  var NEAR_KM = 20;                      // "nearby" radius for the community panel
  var PIXEL_MODE_BELOW = 4;              // draw circles instead of hexagons when a hexagon is under 4 px wide
  var FORECAST_COLOUR = "rgba(255,159,28,0.9)";
  var FIRE_COLOUR = "rgba(255,45,45,0.95)";

  var MODES = {
    exp32_stacked: {
      toggle: "Forecast for tomorrow",
      legend: "Forecast to burn tomorrow (probability ≥ 0.311)",
      statForecast: "Forecast to burn tomorrow",
      statCheck: "Yesterday's forecast came true",
      nearForecast: "Forecast to burn tomorrow within " + NEAR_KM + " km"
    },
    exp39_watch_list: {
      toggle: "New-fire watch list for tomorrow",
      legend: "On tomorrow's new-fire watch list (top 50 quiet cells per Fire Centre)",
      statForecast: "On tomorrow's watch list",
      statCheck: "Yesterday's watch list caught",
      nearForecast: "Watch-list cells within " + NEAR_KM + " km"
    }
  };

  var $ = function (id) { return document.getElementById(id); };
  var els = {
    alertLevel: $("alert-level"), alertText: $("alert-text"),
    showForecast: $("show-forecast"), showFires: $("show-fires"),
    showCommunities: $("show-communities"), showCentres: $("show-centres"),
    forecastToggle: $("forecast-toggle-label"), legendForecast: $("legend-forecast"),
    statFires: $("stat-fires"), statForecast: $("stat-forecast"), statForecastLabel: $("stat-forecast-label"),
    statCheck: $("stat-check"), statCheckLabel: $("stat-check-label"), statCheckNote: $("stat-check-note"),
    commName: $("comm-name"), commStatus: $("comm-status"), commFacts: $("comm-facts"),
    search: $("search"), searchForm: $("search-form"), list: $("community-list"),
    play: $("btn-play"), prev: $("btn-prev"), next: $("btn-next"), speed: $("speed"),
    scrub: $("scrub"), scrubLabel: $("scrub-label"), bars: $("bars")
  };

  function store(key, value) {
    try {
      if (value === undefined) return window.localStorage.getItem(key);
      window.localStorage.setItem(key, value);
    } catch (e) { return null; }
    return null;
  }

  // ---- Map ----
  var map = L.map("map", { zoomSnap: 0.25, minZoom: 2, maxZoom: 14, worldCopyJump: true });
  var bcBounds = L.geoJSON(BOUNDARY).getBounds();
  map.fitBounds(bcBounds, { padding: [12, 12] });

  var ResetControl = L.Control.extend({
    options: { position: "topright" },
    onAdd: function () {
      var btn = L.DomUtil.create("button", "leaflet-bar reset-view");
      btn.type = "button";
      btn.textContent = "Show all of BC";
      L.DomEvent.disableClickPropagation(btn);
      L.DomEvent.on(btn, "click", function () { map.fitBounds(bcBounds, { padding: [12, 12] }); });
      return btn;
    }
  });
  map.addControl(new ResetControl());

  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 16, attribution: "Tiles &copy; Esri"
  }).addTo(map);
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 16, pane: "shadowPane", opacity: 0.8
  }).addTo(map);

  L.geoJSON(BOUNDARY, { style: { color: "#8fa3b8", weight: 1.2, fillOpacity: 0 }, interactive: false }).addTo(map);

  var centreLayer = L.layerGroup();
  if (window.FIRE_CENTRES) {
    L.geoJSON(window.FIRE_CENTRES, {
      style: { color: "#f5c542", weight: 1.3, dashArray: "5 4", fillOpacity: 0, interactive: false },
      onEachFeature: function (feature, layer) {
        var name = feature.properties.name;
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
  var XY = new Float32Array(bytes(window.CELL_XY).buffer);       // centre x, y (Web Mercator, 0..1)
  var OFF = new Int16Array(bytes(window.CELL_CORNERS).buffer);   // 6 corners as offsets from the centre
  var UNIT = window.CELL_CORNER_UNIT;
  var HEX = window.CELL_HEX_SIZE;

  function cellLatLng(i) {
    var x = XY[2 * i], y = XY[2 * i + 1];
    return [Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180 / Math.PI, x * 360 - 180];
  }
  function km(lat1, lng1, lat2, lng2) {
    var r = Math.PI / 180, dLat = (lat2 - lat1) * r, dLng = (lng2 - lng1) * r;
    var a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
      Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
    return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }
  function compass(lat1, lng1, lat2, lng2) {
    var r = Math.PI / 180;
    var y = Math.sin((lng2 - lng1) * r) * Math.cos(lat2 * r);
    var x = Math.cos(lat1 * r) * Math.sin(lat2 * r) - Math.sin(lat1 * r) * Math.cos(lat2 * r) * Math.cos((lng2 - lng1) * r);
    var deg = (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(deg / 45) % 8];
  }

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

  // ---- Canvas layer: tomorrow's forecast (orange) under today's fires (red) ----
  var HexLayer = L.Layer.extend({
    onAdd: function (m) {
      this._map = m;
      this._canvas = L.DomUtil.create("canvas", "hex-canvas leaflet-zoom-hide");
      m.getPanes().overlayPane.appendChild(this._canvas);
      m.on("moveend zoomend resize", this.redraw, this);
      this.redraw();
    },
    onRemove: function (m) { m.off("moveend zoomend resize", this.redraw, this); this._canvas.remove(); },
    setLists: function (forecast, fires) { this._forecast = forecast; this._fires = fires; this.redraw(); },
    redraw: function () {
      if (this._pending) return;
      this._pending = true;
      var self = this;
      requestAnimationFrame(function () { self._pending = false; self._draw(); });
    },
    _draw: function () {
      var m = this._map;
      if (!m) return;
      var t0 = performance.now();
      var size = m.getSize(), w = size.x, h = size.y, cv = this._canvas;
      if (cv.width !== w) cv.width = w;
      if (cv.height !== h) cv.height = h;
      L.DomUtil.setPosition(cv, m.containerPointToLayerPoint([0, 0]));
      var ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, w, h);
      var scale = 256 * Math.pow(2, m.getZoom());
      var o = m.getPixelBounds().min, ox = o.x, oy = o.y;
      var zoomedIn = HEX * scale >= PIXEL_MODE_BELOW;

      var mark = function (list, colour, size, r) {
        if (!list || !list.length) return;
        ctx.beginPath();
        if (zoomedIn) {
          hexPaths(ctx, list, scale, ox, oy, size);
        } else {
          for (var n = 0; n < list.length; n++) {
            var j = list[n], px = XY[2 * j] * scale - ox, py = XY[2 * j + 1] * scale - oy;
            if (px < -4 || py < -4 || px > w + 4 || py > h + 4) continue;
            ctx.moveTo(px + r, py);
            ctx.arc(px, py, r, 0, 2 * Math.PI);
          }
        }
        ctx.fillStyle = colour;
        ctx.fill();
      };
      if (els.showForecast.checked) mark(this._forecast, FORECAST_COLOUR, 1, 3.2);
      if (els.showFires.checked) mark(this._fires, FIRE_COLOUR, 0.55, 1.8);
      window.__lastDrawMs = Math.round(performance.now() - t0);
    }
  });
  var hexLayer = new HexLayer().addTo(map);
  centreLayer.addTo(map);

  // ---- Communities layer ----
  var communityLayer = L.layerGroup().addTo(map);
  var selectedMarker = null, spotMarker = null, radiusCircle = null;
  COMMUNITIES.forEach(function (c) {
    var mk = L.circleMarker([c.lat, c.lng], {
      radius: 4, color: "#1b2733", weight: 1.5, fillColor: "#ffffff", fillOpacity: 1
    });
    mk.bindTooltip(c.name, { className: "comm-tip", direction: "top", offset: [0, -4] });
    mk.on("click", function (e) { L.DomEvent.stopPropagation(e); select(c, false); });
    c.marker = mk;
    communityLayer.addLayer(mk);
    var o = document.createElement("option");
    o.value = c.name;
    els.list.appendChild(o);
  });

  // ---- Day files (one per model per day, loaded on demand) ----
  var loading = {};
  function dayFile(key, d, done) {
    if (d < 0 || d >= DAYS) { done(null); return; }
    var cache = (window.__DAYS = window.__DAYS || {})[key] || (window.__DAYS[key] = {});
    if (cache[d] && cache[d].ready) { done(cache[d]); return; }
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
    s.onerror = function () { var cbs = loading[tag]; delete loading[tag]; cbs.forEach(function (f) { f(null); }); };
    document.body.appendChild(s);
  }

  // ---- State ----
  var mode = "exp32_stacked";
  var today = DEFAULT_DAY;
  var view = { fires: [], forecast: [] };   // cell indices: fires detected today, forecast for tomorrow
  var place = null;                          // { name, lat, lng }
  var playing = false, timer = null, request = 0;

  function dateOf(i, opts) {
    return new Date(START.getTime() + i * 86400000).toLocaleDateString("en-CA", opts ||
      { weekday: "short", month: "short", day: "numeric", year: "numeric" });
  }
  function fmt(n) { return n.toLocaleString("en-CA"); }
  function pct(x) { var v = 100 * x; return (v > 0 && v < 1 ? v.toFixed(1) : Math.round(v)) + "%"; }

  // Fire activity level from the season's distribution of daily fire cells (thirds).
  var levels = (function () {
    var f = SUMMARY[FIRES_KEY].fires.slice().sort(function (a, b) { return a - b; });
    return { moderate: f[Math.floor(f.length / 3)], high: f[Math.floor(2 * f.length / 3)] };
  })();

  function show(i, after) {
    today = Math.max(0, Math.min(DAYS - 1, i));
    var mine = ++request, want = today, wantMode = mode, got = 0, fires = null, forecast = null;
    renderNumbers();
    var finish = function () {
      if (++got < 2 || mine !== request) return;
      view.fires = fires ? fires.det : [];
      view.forecast = forecast ? forecast.top : [];
      hexLayer.setLists(view.forecast, view.fires);
      renderPlace();
      if (after) after();
    };
    dayFile(FIRES_KEY, want, function (d) { fires = d; finish(); });           // fires detected today
    dayFile(wantMode, want + 1, function (d) { forecast = d; finish(); });     // forecast made today for tomorrow
    dayFile(FIRES_KEY, want + 1, function () {});                              // prefetch the next day
    if (wantMode !== FIRES_KEY) dayFile(wantMode, want + 2, function () {});
  }

  function renderNumbers() {
    var s32 = SUMMARY[FIRES_KEY], sm = SUMMARY[mode], t = MODES[mode];
    var fires = s32.fires[today], hasTomorrow = today + 1 < DAYS;

    // Alert strip
    var level = fires >= levels.high ? "high" : fires >= levels.moderate ? "moderate" : "low";
    els.alertLevel.className = "alert-level " + level;
    els.alertLevel.textContent = "Fire activity: " + level.charAt(0).toUpperCase() + level.slice(1);
    var byC = s32.fires_by_centre[today], names = s32.centres, top = 0;
    for (var c = 1; c < byC.length; c++) if (byC[c] > byC[top]) top = c;
    var parts = [dateOf(today), fmt(fires) + " fire cells detected across BC"];
    if (fires > 0) parts.push("most in " + names[top] + " Fire Centre (" + fmt(byC[top]) + ")");
    if (hasTomorrow) parts.push(fmt(sm.flagged[today + 1]) + (mode === FIRES_KEY ? " cells forecast to burn tomorrow" : " cells on tomorrow's new-fire watch list"));
    els.alertText.textContent = parts.join(" · ");

    // Today in BC
    els.statFires.textContent = fmt(fires);
    els.statForecastLabel.textContent = t.statForecast;
    els.statForecast.textContent = hasTomorrow ? fmt(sm.flagged[today + 1]) : "–";
    els.statCheckLabel.textContent = t.statCheck;
    if (mode === FIRES_KEY) {
      var fl = sm.flagged[today];
      els.statCheck.textContent = fl ? pct(sm.hits[today] / fl) : "–";
      els.statCheckNote.textContent = fl
        ? fmt(sm.hits[today]) + " of the " + fmt(fl) + " cells forecast yesterday are burning today."
        : "Nothing was forecast to burn today.";
    } else {
      els.statCheck.textContent = sm.hits[today] + " of " + sm.fires[today];
      els.statCheckNote.textContent = "New fires today in quiet areas that were on yesterday's watch list.";
    }

    // Timeline
    els.scrub.value = today;
    els.scrubLabel.textContent = "Today: " + dateOf(today, { month: "short", day: "numeric", year: "numeric" }) +
      (hasTomorrow ? " → forecast for " + dateOf(today + 1, { month: "short", day: "numeric" }) : "");
    Array.prototype.forEach.call(els.bars.children, function (b, j) {
      b.setAttribute("aria-current", j === today ? "true" : "false");
    });
  }

  // ---- My community ----
  function select(p, fly) {
    place = p;
    if (selectedMarker) selectedMarker.closeTooltip();
    if (spotMarker) { map.removeLayer(spotMarker); spotMarker = null; }
    if (radiusCircle) map.removeLayer(radiusCircle);
    // Dashed circle: the "nearby" radius used in the panel.
    radiusCircle = L.circle([p.lat, p.lng], {
      radius: NEAR_KM * 1000, color: "#ffffff", weight: 1, dashArray: "4 4", fill: false, interactive: false
    }).addTo(map);
    if (p.marker) {
      selectedMarker = p.marker;
      store("bcww-place", p.name);
    } else {
      spotMarker = L.circleMarker([p.lat, p.lng], { radius: 5, color: "#000", weight: 1, fillColor: "#fff", fillOpacity: 1, interactive: false })
        .bindTooltip("Selected spot", { className: "comm-tip", direction: "top", offset: [0, -4] })
        .addTo(map);
      selectedMarker = spotMarker;
    }
    selectedMarker.openTooltip();
    if (fly) map.flyTo([p.lat, p.lng], 8, { duration: 0.8 });
    renderPlace();
  }

  function renderPlace() {
    if (!place) return;
    els.commName.textContent = place.name;
    var nearest = Infinity, dir = "", firesNear = 0;
    view.fires.forEach(function (i) {
      var ll = cellLatLng(i), d = km(place.lat, place.lng, ll[0], ll[1]);
      if (d < nearest) { nearest = d; dir = compass(place.lat, place.lng, ll[0], ll[1]); }
      if (d <= NEAR_KM) firesNear++;
    });
    var forecastNear = 0;
    view.forecast.forEach(function (i) {
      var ll = cellLatLng(i);
      if (km(place.lat, place.lng, ll[0], ll[1]) <= NEAR_KM) forecastNear++;
    });

    var status, cls;
    if (nearest <= 10) { status = "Fire nearby"; cls = "danger"; }
    else if (nearest <= 30 || forecastNear > 0) { status = "Watch"; cls = "watch"; }
    else { status = "No nearby activity"; cls = "ok"; }
    els.commStatus.hidden = false;
    els.commStatus.className = "status-pill " + cls;
    els.commStatus.textContent = status;

    var facts = [
      ["Nearest fire today", nearest === Infinity ? "None detected" : Math.round(nearest) + " km " + dir],
      ["Fire cells within " + NEAR_KM + " km today", fmt(firesNear)],
      [MODES[mode].nearForecast, today + 1 < DAYS ? fmt(forecastNear) : "–"]
    ];
    els.commFacts.innerHTML = "";
    facts.forEach(function (f) {
      var li = document.createElement("li"), a = document.createElement("span"), b = document.createElement("span");
      a.textContent = f[0]; b.textContent = f[1];
      li.appendChild(a); li.appendChild(b);
      els.commFacts.appendChild(li);
    });
  }

  function findCommunity(text) {
    var q = (text || "").trim().toLowerCase();
    if (!q) return null;
    return COMMUNITIES.filter(function (c) { return c.name.toLowerCase() === q; })[0] ||
      COMMUNITIES.filter(function (c) { return c.name.toLowerCase().indexOf(q) === 0; })[0] ||
      COMMUNITIES.filter(function (c) { return c.name.toLowerCase().indexOf(q) >= 0; })[0] || null;
  }
  els.searchForm.addEventListener("submit", function (e) {
    e.preventDefault();
    var c = findCommunity(els.search.value);
    if (c) { els.search.value = c.name; select(c, true); }
  });
  els.search.addEventListener("change", function () {
    var c = findCommunity(els.search.value);
    if (c) { els.search.value = c.name; select(c, true); }
  });

  map.on("click", function (e) {
    var lat = e.latlng.lat, lng = ((e.latlng.lng + 540) % 360) - 180;
    select({ name: "Selected spot (" + lat.toFixed(2) + ", " + lng.toFixed(2) + ")", lat: lat, lng: lng }, false);
  });

  // ---- Mode tabs ----
  var tabs = document.querySelectorAll(".mode");
  function setMode(key) {
    mode = key;
    store("bcww-mode", key);
    Array.prototype.forEach.call(tabs, function (t) { t.setAttribute("aria-selected", t.dataset.mode === key ? "true" : "false"); });
    els.forecastToggle.textContent = MODES[key].toggle;
    els.legendForecast.textContent = MODES[key].legend;
    document.getElementById("legend-hit").hidden = key !== "exp32_stacked";   // watch-list cells are quiet, so never burning today
    show(today);
  }
  Array.prototype.forEach.call(tabs, function (t) {
    t.addEventListener("click", function () { pause(); setMode(t.dataset.mode); });
  });

  // ---- Timeline ----
  (function buildBars() {
    var f = SUMMARY[FIRES_KEY].fires, maxF = Math.max(1, Math.max.apply(null, f));
    var frag = document.createDocumentFragment();
    for (var i = 0; i < DAYS; i++) {
      var b = document.createElement("button");
      b.type = "button";
      b.title = dateOf(i) + ": " + fmt(f[i]) + " fire cells";
      b.setAttribute("aria-label", b.title);
      b.style.height = Math.max(2, Math.round(100 * Math.sqrt(f[i] / maxF))) + "%";
      b.dataset.index = i;
      frag.appendChild(b);
    }
    els.bars.appendChild(frag);
    els.scrub.max = DAYS - 1;
  })();
  els.bars.addEventListener("click", function (e) {
    var b = e.target.closest("button");
    if (b && b.dataset.index) { pause(); show(parseInt(b.dataset.index, 10)); }
  });

  function step() {
    if (!playing) return;
    if (today >= DAYS - 1) { pause(); return; }
    show(today + 1, function () {
      if (playing) timer = setTimeout(step, 1000 / parseFloat(els.speed.value));
    });
  }
  function play() {
    if (playing) return;
    playing = true;
    els.play.textContent = "❚❚ Pause";
    els.play.setAttribute("aria-label", "Pause");
    if (today >= DAYS - 1) show(0, function () { timer = setTimeout(step, 1000 / parseFloat(els.speed.value)); });
    else step();
  }
  function pause() {
    playing = false;
    if (timer) { clearTimeout(timer); timer = null; }
    els.play.textContent = "▶ Play";
    els.play.setAttribute("aria-label", "Play");
  }
  els.play.addEventListener("click", function () { playing ? pause() : play(); });
  els.prev.addEventListener("click", function () { pause(); show(today - 1); });
  els.next.addEventListener("click", function () { pause(); show(today + 1); });
  els.speed.addEventListener("change", function () { if (playing) { pause(); play(); } });
  els.scrub.addEventListener("input", function () { pause(); show(parseInt(els.scrub.value, 10)); });

  // ---- Layers ----
  els.showForecast.addEventListener("change", function () { hexLayer.redraw(); });
  els.showFires.addEventListener("change", function () { hexLayer.redraw(); });
  els.showCommunities.addEventListener("change", function () {
    if (els.showCommunities.checked) map.addLayer(communityLayer); else map.removeLayer(communityLayer);
  });
  els.showCentres.addEventListener("change", function () {
    if (els.showCentres.checked) map.addLayer(centreLayer); else map.removeLayer(centreLayer);
  });

  document.addEventListener("keydown", function (e) {
    if (e.target && /input|select|textarea|button/i.test(e.target.tagName)) return;
    if (e.target && e.target.closest && e.target.closest("#map")) return;
    if (e.code === "Space") { e.preventDefault(); playing ? pause() : play(); }
    if (e.code === "ArrowRight") { pause(); show(today + 1); }
    if (e.code === "ArrowLeft") { pause(); show(today - 1); }
  });

  // ---- Start ----
  var savedMode = store("bcww-mode");
  var startPlace = findCommunity(store("bcww-place") || DEFAULT_PLACE);
  if (startPlace) { place = startPlace; els.search.value = startPlace.name; }
  setMode(MODES[savedMode] ? savedMode : "exp32_stacked");
  if (startPlace) select(startPlace, false);
})();
