/* FD-ToolBench project page: navigation, demos with synced audio, leaderboard and the stage gap chart. */
(function () {
  "use strict";
  var D = window.FDTB;
  if (!D) return;
  var AG = {};
  D.agents.forEach(function (a) { AG[a.id] = a; });
  var SVGNS = "http://www.w3.org/2000/svg";
  var COLORS = {
    user: ["#BCCBEF", "#3169D6"], other: ["#D3D6E1", "#8D93AD"], radio: ["#D3D6E1", "#8D93AD"],
    much: "#D85519", tool: "#1D2142", stage1: "#3169D6", stage2: "#C5458C", ink: "#1D2142"
  };
  var STAGE_NAME = { 1: "Live tool calling", 2: "Result delivery", 0: "Both stages" };
  var FONT = "Inter, system-ui, sans-serif", TNUM = "font-variant-numeric: tabular-nums";
  var ICON = { user: "assets/icons/user.svg", other: "assets/icons/other.svg", radio: "assets/icons/radio.svg",
               agent: "assets/icons/agent.svg", tool: "assets/icons/tool.svg" };

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function sv(tag, attrs) {
    var e = document.createElementNS(SVGNS, tag);
    for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) e.setAttribute(k, attrs[k]);
    return e;
  }
  function icon(src, alt) { var i = el("img"); i.src = src; i.alt = alt || ""; i.width = 30; i.height = 30; return i; }
  function fmt(t) { t = Math.max(0, t || 0); var m = Math.floor(t / 60), s = Math.floor(t % 60); return m + ":" + (s < 10 ? "0" : "") + s; }
  function secs(t) { return (Math.round(t * 10) / 10).toFixed(1) + " s"; }
  function decBadge(n, small) {
    var b = el("span", "dec d" + n + (small ? " sm" : ""), String(n));
    b.setAttribute("aria-hidden", "true");
    return b;
  }

  /* ---------------------------------------------------------------- navigation */
  /* the bar stays clear at top of hero, gets a frosted navy backdrop while scrolling over hero, and turns white before the stats card */
  var nav = document.querySelector(".nav");
  var hero = document.getElementById("hero");
  function onScroll() {
    var y = window.scrollY;
    var edge = hero ? hero.offsetHeight - 160 : 8;
    var solid = y > edge;
    nav.classList.toggle("solid", solid);
    nav.classList.toggle("scrolled", !solid && y > 12);
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  onScroll();
  var links = Array.prototype.slice.call(document.querySelectorAll(".nav-links a"));
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) { a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id); });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    links.forEach(function (a) { var s = document.querySelector(a.getAttribute("href")); if (s) io.observe(s); });
  }

  /* ---------------------------------------------------------------- names that never break at their hyphen */
  var NAME_RE = /FD-ToolBench|GPT-Live|MOSS-Live|Qwen3\.8-Omni-Flash/g;
  function keepNames(root) {
    if (!root || !document.createTreeWalker) return;
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        var p = n.parentNode;
        if (!p || (p.closest && p.closest("pre, code, svg, script, .nw, .chip"))) return NodeFilter.FILTER_REJECT;
        /* a span inside a flex or grid box would become its own column, so those boxes keep their text as it is */
        var d = window.getComputedStyle(p).display;
        if (d.indexOf("flex") >= 0 || d.indexOf("grid") >= 0) return NodeFilter.FILTER_REJECT;
        NAME_RE.lastIndex = 0;
        return NAME_RE.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      }
    });
    var found = [];
    while (walker.nextNode()) found.push(walker.currentNode);
    found.forEach(function (n) {
      var s = n.nodeValue, frag = document.createDocumentFragment(), last = 0, m;
      NAME_RE.lastIndex = 0;
      while ((m = NAME_RE.exec(s))) {
        if (m.index > last) frag.appendChild(document.createTextNode(s.slice(last, m.index)));
        frag.appendChild(el("span", "nw", m[0]));
        last = m.index + m[0].length;
      }
      if (last < s.length) frag.appendChild(document.createTextNode(s.slice(last)));
      n.parentNode.replaceChild(frag, n);
    });
  }

  /* ---------------------------------------------------------------- copy buttons */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var ta = el("textarea"); ta.value = text; ta.setAttribute("readonly", "");
      ta.style.position = "fixed"; ta.style.opacity = "0"; document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy") ? resolve() : reject(); } catch (err) { reject(err); }
      document.body.removeChild(ta);
    });
  }
  Array.prototype.forEach.call(document.querySelectorAll(".copy"), function (btn) {
    btn.addEventListener("click", function () {
      var pre = btn.parentElement.querySelector("pre");
      copyText(pre.textContent.replace(/\s+$/, "") + "\n").then(function () {
        btn.textContent = "Copied"; btn.classList.add("done");
        setTimeout(function () { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1600);
      }, function () {});
    });
  });

  /* ---------------------------------------------------------------- enlarged figures */
  var layer = document.getElementById("zoom-layer");
  var zBody = document.getElementById("zoom-body");
  var zTitle = document.getElementById("zoom-title");
  var zClose = document.getElementById("zoom-close");
  var zHint = document.getElementById("zoom-hint");
  var zReturn = null;
  /* the copy gets its own ids, so its clip paths and gradients never point back into the page */
  function reid(svg) {
    var map = {};
    Array.prototype.forEach.call(svg.querySelectorAll("[id]"), function (n) { map[n.id] = "z-" + n.id; n.id = map[n.id]; });
    Array.prototype.forEach.call(svg.querySelectorAll("*"), function (n) {
      Array.prototype.forEach.call(n.attributes, function (a) {
        var v = a.value;
        if (v.indexOf("url(#") >= 0) v = v.replace(/url\(#([^)]+)\)/g, function (m, id) { return map[id] ? "url(#" + map[id] + ")" : m; });
        if ((a.name === "href" || a.name === "xlink:href") && v.charAt(0) === "#" && map[v.slice(1)]) v = "#" + map[v.slice(1)];
        if (v !== a.value) n.setAttribute(a.name, v);
      });
    });
    return svg;
  }
  function openZoom(fig) {
    var svg = fig.querySelector(".frame svg");
    if (!svg || !layer) return;
    var sheet = el("div", "sheet");
    sheet.appendChild(reid(svg.cloneNode(true)));
    while (zBody.firstChild) zBody.removeChild(zBody.firstChild);
    zBody.appendChild(sheet);
    var cap = fig.querySelector("figcaption b");
    zTitle.textContent = cap ? cap.textContent.replace(/\.$/, "") : "Figure";
    zReturn = document.activeElement;
    layer.hidden = false;
    document.body.classList.add("zooming");
    zBody.scrollLeft = 0;
    if (zHint) zHint.hidden = zBody.scrollWidth <= zBody.clientWidth + 1;  /* only when the figure is wider than the screen */
    zClose.focus();
  }
  function closeZoom() {
    if (!layer || layer.hidden) return;
    layer.hidden = true;
    while (zBody.firstChild) zBody.removeChild(zBody.firstChild);
    document.body.classList.remove("zooming");
    if (zReturn && zReturn.focus) zReturn.focus();
  }
  if (layer) {
    Array.prototype.forEach.call(document.querySelectorAll(".figure"), function (fig) {
      var b = fig.querySelector(".zoom"), f = fig.querySelector(".frame");
      if (b) b.addEventListener("click", function () { openZoom(fig); });
      if (f) f.addEventListener("click", function () { openZoom(fig); });
    });
    zClose.addEventListener("click", closeZoom);
    layer.addEventListener("click", function (ev) { if (ev.target === layer || ev.target === zBody) closeZoom(); });
    document.addEventListener("keydown", function (ev) {
      if (layer.hidden) return;
      if (ev.key === "Escape") { ev.preventDefault(); closeZoom(); }
      else if (ev.key === "Tab") { ev.preventDefault(); zClose.focus(); }
    });
  }

  /* ---------------------------------------------------------------- audio player with waveform */
  var ALPH = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  var current = null;

  function Player(clip, onTime) {
    var self = this;
    this.clip = clip;
    this.onTime = onTime || function () {};
    this.dur = clip.dur;
    this.peaks = Array.prototype.map.call(clip.peaks, function (c) { return ALPH.indexOf(c) / 63; });
    this.uid = "w" + Math.random().toString(36).slice(2, 8);
    this.audio = new Audio();
    this.audio.preload = "metadata";
    this.audio.src = clip.src;

    var root = this.root = el("div", "player");
    var play = this.btn = el("button", "play");
    play.type = "button";
    play.setAttribute("aria-label", "Play");
    play.innerHTML = '<svg class="i-play" viewBox="0 0 20 20" aria-hidden="true"><path d="M6 3.8v12.4c0 .8.9 1.3 1.6.9l10-6.2c.6-.4.6-1.3 0-1.7l-10-6.2C6.9 2.5 6 3 6 3.8z" fill="currentColor"/></svg>' +
                     '<svg class="i-pause" viewBox="0 0 20 20" aria-hidden="true"><rect x="4.5" y="3.5" width="4" height="13" rx="1.3" fill="currentColor"/><rect x="11.5" y="3.5" width="4" height="13" rx="1.3" fill="currentColor"/></svg>';
    root.appendChild(play);

    var box = this.box = el("div", "wave-box");
    var svg = this.svg = sv("svg", { "class": "wave", role: "slider", tabindex: "0", "aria-label": "Seek",
                                    "aria-valuemin": "0", "aria-valuemax": String(Math.round(this.dur)) });
    box.appendChild(svg);
    this.hover = el("div", "hover-time");
    box.appendChild(this.hover);

    var foot = el("div", "wave-foot");
    var lanes = clip.lanes.map(function (l) { return l[2]; });
    var keys = [["user", "User speech"]];
    if (lanes.indexOf("other") >= 0) keys.push(["other", "Another voice"]);
    if (clip.pauses && clip.pauses.length) keys.push(["pause", "Pause"]);
    keys.forEach(function (k) {
      var s = el("span", "key"), i = el("i");
      i.style.background = k[0] === "pause" ? "#E3E6EF" : COLORS[k[0]][1];
      s.appendChild(i); s.appendChild(document.createTextNode(k[1])); foot.appendChild(s);
    });
    this.timeEl = el("span", "time", "0:00 / " + fmt(this.dur));
    foot.appendChild(this.timeEl);
    root.appendChild(box);
    root.appendChild(foot);

    if (clip.events && clip.events.length) {
      var ul = el("ul", "events");
      clip.events.forEach(function (ev) {
        var li = el("li"), b = el("button");
        b.type = "button";
        b.setAttribute("aria-label", "Play from " + secs(ev.t) + ": " + ev.text);
        var dot = el("span", "dot " + ev.kind); dot.setAttribute("aria-hidden", "true");
        b.appendChild(dot);
        b.appendChild(el("span", "t", secs(ev.t)));
        b.appendChild(el("span", "", ev.text));
        b.addEventListener("click", function () { self.seek(Math.max(0, ev.t - 2)); self.play(); });
        li.appendChild(b); ul.appendChild(li);
      });
      this.eventsEl = ul;
    }

    play.addEventListener("click", function () { self.toggle(); });
    var a = this.audio;
    a.addEventListener("play", function () { play.classList.add("on"); play.setAttribute("aria-label", "Pause"); self.loop(); });
    a.addEventListener("pause", function () { play.classList.remove("on"); play.setAttribute("aria-label", "Play"); self.update(); });
    a.addEventListener("ended", function () { self.update(); });
    a.addEventListener("seeked", function () { self.update(); });

    var dragging = false;
    function tAt(ev) {
      var r = svg.getBoundingClientRect();
      return Math.min(self.dur, Math.max(0, (ev.clientX - r.left) / r.width * self.dur));
    }
    svg.addEventListener("pointerdown", function (ev) {
      dragging = true; svg.setPointerCapture(ev.pointerId); self.seek(tAt(ev));
    });
    svg.addEventListener("pointermove", function (ev) {
      var t = tAt(ev), r = svg.getBoundingClientRect();
      self.hover.textContent = fmt(t);
      self.hover.style.left = (ev.clientX - r.left) + "px";
      self.hover.style.opacity = "1";
      self.hoverLine.setAttribute("x1", ev.clientX - r.left); self.hoverLine.setAttribute("x2", ev.clientX - r.left);
      self.hoverLine.setAttribute("opacity", "1");
      if (dragging) self.seek(t);
    });
    function endDrag() { dragging = false; }
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    svg.addEventListener("pointerleave", function () { self.hover.style.opacity = "0"; if (self.hoverLine) self.hoverLine.setAttribute("opacity", "0"); });
    svg.addEventListener("keydown", function (ev) {
      var t = self.audio.currentTime, step = ev.shiftKey ? 5 : 1;
      if (ev.key === "ArrowRight" || ev.key === "ArrowUp") self.seek(Math.min(self.dur, t + step));
      else if (ev.key === "ArrowLeft" || ev.key === "ArrowDown") self.seek(Math.max(0, t - step));
      else if (ev.key === "Home") self.seek(0);
      else if (ev.key === "End") self.seek(self.dur);
      else if (ev.key === " " || ev.key === "Enter") self.toggle();
      else return;
      ev.preventDefault();
    });

    if ("ResizeObserver" in window) {
      this.ro = new ResizeObserver(function () { self.layout(); });
      this.ro.observe(box);
    } else {
      window.addEventListener("resize", function () { self.layout(); });
    }
  }

  Player.prototype.mount = function (parent) {
    parent.appendChild(this.root);
    if (this.eventsEl) parent.appendChild(this.eventsEl);
    this.layout();
  };

  Player.prototype.laneAt = function (t) {
    var lanes = this.clip.lanes;
    for (var i = 0; i < lanes.length; i++) if (t >= lanes[i][0] && t < lanes[i][1]) return lanes[i][2];
    return lanes[lanes.length - 1][2];
  };

  Player.prototype.layout = function () {
    var W = Math.round(this.box.clientWidth);
    if (!W || W === this.W) return;
    this.W = W;
    var hasP = !!(this.clip.pauses && this.clip.pauses.length);
    var PIN = hasP ? 34 : 10, TOP = PIN + 16, BOT = TOP + 62, H = BOT + 24, MID = (TOP + BOT) / 2, HALF = (BOT - TOP) / 2;
    this.svgTop = TOP; this.svgBot = BOT;
    var svg = this.svg, dur = this.dur, clip = this.clip, self = this;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("height", H);
    var X = function (t) { return t / dur * W; };

    (clip.pauses || []).forEach(function (p) {
      svg.appendChild(sv("rect", { x: X(p[0]), y: 2, width: Math.max(2, X(p[1]) - X(p[0])), height: BOT + 4, rx: 4, fill: "#E3E6EF" }));
      var tx = sv("text", { x: (X(p[0]) + X(p[1])) / 2, y: 17, "text-anchor": "middle", "font-family": FONT, "font-size": "12", "font-weight": "600", fill: "#4D5375", style: TNUM });
      tx.textContent = p[2];
      svg.appendChild(tx);
    });

    var pitch = W < 520 ? 3.4 : 4, bw = W < 520 ? 2 : 2.4;
    var n = Math.max(40, Math.floor(W / pitch)), per = this.peaks.length / n;
    var base = sv("g", {}), strong = sv("g", { "clip-path": "url(#" + this.uid + ")" });
    var defs = sv("defs", {}), cp = sv("clipPath", { id: this.uid });
    this.clipRect = sv("rect", { x: 0, y: 0, width: 0, height: H });
    cp.appendChild(this.clipRect); defs.appendChild(cp); svg.appendChild(defs);
    var step = W / n;
    for (var i = 0; i < n; i++) {
      var a = Math.floor(i * per), b = Math.max(a + 1, Math.floor((i + 1) * per)), v = 0;
      for (var j = a; j < b && j < this.peaks.length; j++) v = Math.max(v, this.peaks[j]);
      var t = (i + 0.5) / n * dur, lane = this.laneAt(t);
      var h = Math.max(2, v * 2 * HALF), x = i * step + (step - bw) / 2, y = MID - h / 2;
      var attrs = { x: x.toFixed(2), y: y.toFixed(2), width: bw, height: h.toFixed(2), rx: bw / 2 };
      attrs.fill = COLORS[lane][0]; base.appendChild(sv("rect", attrs));
      var s = {}; for (var k in attrs) s[k] = attrs[k];
      s.fill = COLORS[lane][1]; strong.appendChild(sv("rect", s));
    }
    svg.appendChild(base); svg.appendChild(strong);

    (clip.events || []).forEach(function (ev) {
      var c = ev.kind === "much" ? COLORS.much : COLORS.tool, x = X(ev.t);
      svg.appendChild(sv("line", { x1: x, x2: x, y1: PIN + 4, y2: BOT + 6, stroke: c, "stroke-width": 1.5 }));
      svg.appendChild(sv("circle", { cx: x, cy: PIN, r: 5.5, fill: c, stroke: "#F6F7FB", "stroke-width": 2 }));
    });

    var minGap = Math.max(48, W / 7);
    var tickEvery = [1, 2, 5, 10, 15, 20, 30, 60].filter(function (st) { return st * W / dur >= minGap; })[0] || 60;
    for (var tt = 0; tt <= dur + 0.001; tt += tickEvery) {
      var tx2 = X(tt);
      var anchor = tt === 0 ? "start" : (tx2 > W - 18 ? "end" : "middle");
      var lab = sv("text", { x: tx2, y: H - 3, "text-anchor": anchor, "font-family": FONT, "font-size": "11.5", fill: "#636988", style: TNUM });
      lab.textContent = fmt(tt);
      svg.appendChild(lab);
    }

    this.hoverLine = sv("line", { x1: 0, x2: 0, y1: TOP - 8, y2: BOT + 8, stroke: "#1D2142", "stroke-opacity": ".25", "stroke-width": 1, opacity: 0 });
    svg.appendChild(this.hoverLine);
    this.head = sv("line", { x1: 0, x2: 0, y1: TOP - 10, y2: BOT + 10, stroke: "#1D2142", "stroke-width": 1.5, "stroke-linecap": "round", opacity: 0 });
    svg.appendChild(this.head);
    this.update();
  };

  Player.prototype.update = function () {
    var t = this.audio.currentTime || 0, x = t / this.dur * (this.W || 0);
    if (this.clipRect) this.clipRect.setAttribute("width", Math.max(0, x));
    if (this.head) {
      this.head.setAttribute("x1", x); this.head.setAttribute("x2", x);
      this.head.setAttribute("opacity", t > 0.01 || !this.audio.paused ? 1 : 0);
    }
    this.timeEl.textContent = fmt(t) + " / " + fmt(this.dur);
    this.svg.setAttribute("aria-valuenow", String(Math.round(t)));
    this.svg.setAttribute("aria-valuetext", fmt(t) + " of " + fmt(this.dur));
    this.onTime(t, !this.audio.paused || t > 0.01);
  };
  Player.prototype.loop = function () {
    var self = this;
    if (this.raf) cancelAnimationFrame(this.raf);
    var tick = function () { self.update(); if (!self.audio.paused) self.raf = requestAnimationFrame(tick); };
    this.raf = requestAnimationFrame(tick);
  };
  Player.prototype.play = function () {
    if (current && current !== this) current.pause();
    current = this;
    var p = this.audio.play();
    if (p && p.catch) p.catch(function () {});
  };
  Player.prototype.pause = function () { this.audio.pause(); };
  Player.prototype.toggle = function () { if (this.audio.paused) this.play(); else this.pause(); };
  Player.prototype.seek = function (t) {
    try { this.audio.currentTime = t; } catch (err) { /* not loaded yet */ }
    this.update();
  };
  Player.prototype.destroy = function () {
    this.audio.pause();
    if (this.raf) cancelAnimationFrame(this.raf);
    if (this.ro) this.ro.disconnect();
    if (current === this) current = null;
  };

  /* ---------------------------------------------------------------- demos */
  var navEl = document.getElementById("dec-nav");
  var demoEl = document.getElementById("demo");
  var DEMO = {};
  D.demos.forEach(function (d) { DEMO[d.id] = d; });
  var state = { id: D.demos[0].id, v: {} };
  var player = null;

  var GROUPS = [
    { label: "Live tool calling", ids: ["call", "whether", "when", "whose"] },
    { label: "Result delivery", ids: ["report", "speak", "continue"] },
    { label: "Both stages", ids: ["e2e"] }
  ];
  var tabs = [];

  function e2eIcon() {
    var s = el("span", "ico-e2e");
    s.setAttribute("aria-hidden", "true");
    s.innerHTML = '<svg viewBox="0 0 12 12"><path d="M2 6h8M7 3l3 3-3 3" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    return s;
  }

  function buildNav() {
    navEl.setAttribute("role", "tablist");
    navEl.setAttribute("aria-label", "Decisions");
    navEl.setAttribute("aria-orientation", "vertical");
    GROUPS.forEach(function (g) {
      var wrap = el("div", "grp-wrap");
      wrap.appendChild(el("p", "grp-label", g.label));
      var grp = el("div", "grp");
      g.ids.forEach(function (id) {
        var d = DEMO[id], b = el("button", "tab");
        b.type = "button"; b.id = "tab-" + id;
        b.setAttribute("role", "tab");
        b.setAttribute("aria-controls", "demo");
        b.appendChild(d.dec ? decBadge(d.dec) : e2eIcon());
        b.appendChild(el("span", "", d.name));
        b.addEventListener("click", function () { select(id, true); });
        b.addEventListener("keydown", function (ev) {
          var k = tabs.indexOf(b), next = -1;
          if (ev.key === "ArrowDown" || ev.key === "ArrowRight") next = (k + 1) % tabs.length;
          else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") next = (k - 1 + tabs.length) % tabs.length;
          else if (ev.key === "Home") next = 0;
          else if (ev.key === "End") next = tabs.length - 1;
          if (next < 0) return;
          ev.preventDefault(); tabs[next].focus(); tabs[next].click();
        });
        tabs.push(b); grp.appendChild(b);
      });
      wrap.appendChild(grp);
      navEl.appendChild(wrap);
    });
  }

  function select(id, animate) {
    state.id = id;
    tabs.forEach(function (b) {
      var on = b.id === "tab-" + id;
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.tabIndex = on ? 0 : -1;
    });
    demoEl.setAttribute("aria-labelledby", "tab-" + id);
    render(animate);
  }

  function markText(p, text, em) {
    if (!em || text.indexOf(em) < 0) { p.textContent = text; return; }
    var i = text.indexOf(em);
    p.appendChild(document.createTextNode(text.slice(0, i)));
    p.appendChild(el("mark", "", em));
    p.appendChild(document.createTextNode(text.slice(i + em.length)));
  }

  function svgTick(ok) {
    var s = sv("svg", { viewBox: "0 0 14 14", role: "img", "aria-label": ok ? "Meets" : "Fails" });
    if (ok) s.appendChild(sv("path", { d: "M3 7.4l2.6 2.6L11 4.4", fill: "none", stroke: "#757C9B", "stroke-width": "1.7", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    else s.appendChild(sv("path", { d: "M4 4l6 6M10 4l-6 6", fill: "none", stroke: "#D85519", "stroke-width": "1.9", "stroke-linecap": "round" }));
    return s;
  }

  function renderExpect(steps) {
    var box = el("div", "expect");
    steps.forEach(function (s) {
      var row = el("div", "step"), rail = el("span", "rail"), body;
      if (s.k === "call") {
        row.appendChild(icon(ICON.tool, "Tool call"));
        body = el("pre", "call", s.text);
      } else if (s.k === "dont") {
        row.appendChild(rail);
        body = el("div");
        body.appendChild(el("pre", "call dont", s.text));
        body.appendChild(el("p", "cap", "Must not be called"));
        row.classList.add("dont-wrap");
      } else if (s.k === "result") {
        row.appendChild(rail);
        body = el("div");
        body.appendChild(el("div", "result", s.text));
        if (s.at) body.appendChild(el("p", "result-at", "Arrives " + (/^\d/.test(s.at) ? "at " : "") + s.at));
      } else if (s.k === "say") {
        row.appendChild(icon(ICON.agent, "Agent"));
        body = el("div");
        body.appendChild(el("span", "say", s.text));
        if (s.when) body.appendChild(el("p", "say-when", s.when));
      } else if (s.k === "wait") {
        var wm = el("span", "wait-mark"); wm.appendChild(el("i")); row.appendChild(wm);
        body = el("p", "note-step", s.text);
      } else if (s.k === "table") {
        row.appendChild(rail);
        body = el("div");
        var tbl = el("table", "shuttle"), thead = el("thead"), tr = el("tr");
        s.cols.forEach(function (c) { var th = el("th", "", c); th.scope = "col"; tr.appendChild(th); });
        thead.appendChild(tr); tbl.appendChild(thead);
        var tb = el("tbody");
        s.rows.forEach(function (r, ri) {
          var row2 = el("tr", ri === s.answer ? "ans" : "");
          r.forEach(function (cell, ci) {
            var td = el("td");
            if (ci > 0 && ci < r.length - 1) td.appendChild(svgTick(!!cell));
            else td.textContent = cell;
            row2.appendChild(td);
          });
          tb.appendChild(row2);
        });
        tbl.appendChild(tb);
        var sc = el("div"); sc.style.overflowX = "auto"; sc.appendChild(tbl);
        body.appendChild(sc);
        if (s.note) body.appendChild(el("p", "table-note", s.note + ". The highlighted line is the answer."));
      } else {
        row.appendChild(rail);
        body = el("p", "note-step", s.text);
      }
      row.appendChild(body);
      box.appendChild(row);
    });
    return box;
  }

  function renderOutcomes(groups) {
    var wrap = el("div", "outcomes");
    var head = el("div", "head");
    head.appendChild(el("h4", "", "What the eleven agents did"));
    var lg = el("div", "legend");
    [["direct", "Direct agent"], ["delegated", "Delegated agent"]].forEach(function (x) {
      var s = el("span"), m = el("i", "mk " + x[0]); m.setAttribute("aria-hidden", "true");
      s.appendChild(m); s.appendChild(document.createTextNode(x[1])); lg.appendChild(s);
    });
    head.appendChild(lg);
    wrap.appendChild(head);
    var ul = el("ul", "og-list");
    var order = D.agents.map(function (a) { return a.id; });
    groups.forEach(function (g) {
      var li = el("li", "og " + g.kind);
      var sw = el("span", "sw " + g.kind); sw.setAttribute("aria-hidden", "true");
      li.appendChild(sw);
      var lbl = el("p", "lbl", g.label);
      lbl.appendChild(el("span", "n", String(g.agents.length)));
      li.appendChild(lbl);
      var chips = el("ul", "chips");
      g.agents.slice().sort(function (a, b) { return order.indexOf(a) - order.indexOf(b); }).forEach(function (id) {
        var a = AG[id], c = el("li", "chip"), m = el("i", "mk " + a.type);
        m.setAttribute("aria-hidden", "true");
        c.appendChild(m); c.appendChild(document.createTextNode(a.name));
        c.title = a.name + ", " + a.type + " agent";
        chips.appendChild(c);
      });
      li.appendChild(chips);
      if (g.note) li.appendChild(el("p", "note", g.note));
      ul.appendChild(li);
    });
    wrap.appendChild(ul);
    return wrap;
  }

  function render(animate) {
    var d = DEMO[state.id], vi = state.v[d.id] || 0, v = d.variants[vi];
    if (player) { player.destroy(); player = null; }
    while (demoEl.firstChild) demoEl.removeChild(demoEl.firstChild);
    demoEl.classList.remove("fade");
    if (animate) { void demoEl.offsetWidth; demoEl.classList.add("fade"); }

    var top = el("div", "demo-top");
    top.appendChild(d.dec ? decBadge(d.dec) : e2eIcon());
    top.appendChild(el("span", "q", d.name));
    top.appendChild(el("span", "", STAGE_NAME[d.stage]));
    top.appendChild(el("span", "meta", v.scenario));
    demoEl.appendChild(top);
    demoEl.appendChild(el("h3", "", v.title));
    demoEl.appendChild(el("p", "summary", v.summary));
    demoEl.appendChild(el("p", "setting", v.setting));

    if (d.variants.length > 1) {
      var ctl = el("div", "seg-ctl");
      ctl.setAttribute("role", "group");
      ctl.setAttribute("aria-label", "Version");
      d.variants.forEach(function (vv, k) {
        var b = el("button", "", vv.label);
        b.type = "button";
        b.setAttribute("aria-pressed", k === vi ? "true" : "false");
        b.addEventListener("click", function () {
          if (k === (state.v[d.id] || 0)) return;
          var wasPlaying = player && !player.audio.paused;
          state.v[d.id] = k; render(false);
          var again = demoEl.querySelectorAll(".seg-ctl button")[k];
          if (again) again.focus();
          if (wasPlaying && player) player.play();
        });
        ctl.appendChild(b);
      });
      demoEl.appendChild(ctl);
    }

    var lineEls = [];
    var segs = v.segments;
    var playerHost = el("div");
    demoEl.appendChild(playerHost);
    player = new Player(v.clip, function (t, active) {
      var on = -1;
      if (active) {
        for (var i = 0; i < segs.length; i++) if (t >= segs[i].t0 - 0.05) on = i;
        if (on >= 0 && t > segs[on].t1 + 1.2) on = -1;
      }
      lineEls.forEach(function (li, i) { li.classList.toggle("on", i === on); });
    });

    var body = el("div", "demo-body" + (v.expect.some(function (x) { return x.k === "table"; }) ? " stack" : ""));
    var colT = el("div", "col-t");
    colT.appendChild(el("p", "label", v.segments.some(function (s) { return s.who !== "user"; }) ? "What the agent hears" : "What the user says"));
    var ol = el("ol", "lines");
    segs.forEach(function (s) {
      var li = el("li", "line " + s.who);
      li.tabIndex = 0;
      li.setAttribute("aria-label", "Play from " + fmt(s.t0) + ", " + s.name);
      li.appendChild(icon(ICON[s.who] || ICON.user, ""));
      var tx = el("div"), who = el("div", "who");
      who.appendChild(el("b", "", s.name));
      who.appendChild(el("span", "t", fmt(s.t0)));
      tx.appendChild(who);
      var p = el("p"); markText(p, s.text, s.em); tx.appendChild(p);
      li.appendChild(tx);
      var go = function () { player.seek(s.t0); player.play(); };
      li.addEventListener("click", go);
      li.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
      lineEls.push(li); ol.appendChild(li);
    });
    colT.appendChild(ol);
    var colE = el("div", "col-e");
    colE.appendChild(el("p", "label", "What the agent should do"));
    colE.appendChild(renderExpect(v.expect));
    body.appendChild(colT); body.appendChild(colE);
    demoEl.appendChild(body);
    demoEl.appendChild(renderOutcomes(v.outcomes));
    player.mount(playerHost);
    keepNames(demoEl);
  }

  /* a link such as index.html#demo=speak&v=2 opens that demo and version */
  function fromHash() {
    var m = /demo=([a-z0-9]+)(?:&v=(\d+))?/.exec(location.hash || "");
    if (!m || !DEMO[m[1]]) return false;
    state.id = m[1];
    if (m[2]) state.v[m[1]] = Math.max(0, Math.min(DEMO[m[1]].variants.length - 1, parseInt(m[2], 10) - 1));
    return true;
  }
  function toHash() {
    if (!window.history || !history.replaceState) return;
    var vi = state.v[state.id] || 0;
    try { history.replaceState(null, "", "#demo=" + state.id + (vi ? "&v=" + (vi + 1) : "")); } catch (e) { /* some browsers refuse on file:// */ }
  }
  if (navEl && demoEl) {
    var linked = fromHash();
    buildNav();
    select(state.id, false);
    if (linked) {
      var sec = document.getElementById("examples");
      if (sec) setTimeout(function () { sec.scrollIntoView(); }, 0);
    }
    navEl.addEventListener("click", function (ev) { if (ev.target.closest && ev.target.closest(".tab")) toHash(); });
    demoEl.addEventListener("click", function (ev) { if (ev.target.closest && ev.target.closest(".seg-ctl button")) toHash(); });
  }

  /* ---------------------------------------------------------------- leaderboard */
  var B = D.board;
  var lb = { suite: "live", key: null, desc: true };
  var tableEl = document.getElementById("lb-table");
  var noteEl = document.getElementById("lb-note");
  var FILL = { live: COLORS.stage1, delivery: COLORS.stage2, e2e: COLORS.ink };

  function arrowSvg(desc) {
    var s = sv("svg", { "class": "arrow", viewBox: "0 0 10 10", "aria-hidden": "true" });
    s.appendChild(sv("path", { d: desc ? "M2 3.5l3 3 3-3" : "M2 6.5l3-3 3 3", fill: "none", stroke: "currentColor", "stroke-width": "1.5", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    return s;
  }

  function renderBoard() {
    var cfg = B[lb.suite], cols = cfg.cols;
    while (tableEl.firstChild) tableEl.removeChild(tableEl.firstChild);
    var best = cols.map(function (c, i) {
      var vals = D.agents.map(function (a) { return cfg.rows[a.id][i]; }).filter(function (x) { return x !== null; });
      return Math.max.apply(null, vals);
    });
    var thead = el("thead"), tr = el("tr");
    var th0 = el("th", "sortable" + (lb.key === null ? "" : ""));
    th0.scope = "col";
    var h0 = el("span", "hd"); h0.style.alignItems = "flex-start";
    var t0 = el("span", "top", "Agent"); h0.appendChild(t0);
    h0.appendChild(el("span", "cnt", lb.key === null ? "Grouped as in the paper" : "Select to regroup"));
    th0.appendChild(h0);
    th0.tabIndex = 0;
    th0.addEventListener("click", function () { lb.key = null; renderBoard(); });
    th0.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); th0.click(); } });
    tr.appendChild(th0);
    cols.forEach(function (c, i) {
      var th = el("th", "sortable" + (c.main ? " main" : "") + (lb.key === i ? " sorted" : ""));
      th.scope = "col"; th.tabIndex = 0;
      th.setAttribute("aria-sort", lb.key === i ? (lb.desc ? "descending" : "ascending") : "none");
      var hd = el("span", "hd"), top = el("span", "top");
      if (c.dec) top.appendChild(decBadge(c.dec, true));
      top.appendChild(document.createTextNode(c.label));
      top.appendChild(arrowSvg(lb.key === i ? lb.desc : true));
      hd.appendChild(top);
      hd.appendChild(el("span", "cnt", c.count ? "of " + c.n : String(c.n)));
      th.appendChild(hd);
      th.addEventListener("click", function () {
        if (lb.key === i) lb.desc = !lb.desc; else { lb.key = i; lb.desc = true; }
        renderBoard();
      });
      th.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); th.click(); } });
      tr.appendChild(th);
    });
    thead.appendChild(tr); tableEl.appendChild(thead);

    var tbody = el("tbody");
    function row(a) {
      var r = el("tr"), td = el("td"), ag = el("span", "agent"), m = el("i", "mk " + a.type);
      m.setAttribute("aria-hidden", "true");
      ag.appendChild(m); ag.appendChild(document.createTextNode(a.name));
      td.appendChild(ag); r.appendChild(td);
      cols.forEach(function (c, i) {
        var v = cfg.rows[a.id][i], cell = el("td", c.main ? "main" : "");
        if (v === null) {
          var na = el("span", "na", "\u2013"); na.title = "Not supported"; na.setAttribute("aria-label", "Not supported");
          cell.appendChild(na);
        } else {
          var txt = c.count ? v + "/" + c.n : v.toFixed(1);
          var node = v === best[i] ? el("b", "", txt) : document.createTextNode(txt);
          if (c.main) {
            var mt = el("span", "meter"), track = el("span", "track"), fill = el("span", "fill");
            fill.style.width = Math.max(0, Math.min(100, v)) + "%";
            fill.style.background = FILL[lb.suite];
            track.appendChild(fill); track.setAttribute("aria-hidden", "true");
            mt.appendChild(track); mt.appendChild(node); cell.appendChild(mt);
          } else cell.appendChild(node);
        }
        r.appendChild(cell);
      });
      return r;
    }
    function grpRow(label) {
      var r = el("tr", "grp"), td = el("td", "", label), rest = el("td");
      rest.colSpan = cols.length; r.appendChild(td); r.appendChild(rest); return r;
    }
    if (lb.key === null) {
      [["direct", "Direct agents"], ["delegated", "Delegated agents"]].forEach(function (g) {
        tbody.appendChild(grpRow(g[1]));
        D.agents.filter(function (a) { return a.type === g[0]; }).forEach(function (a) { tbody.appendChild(row(a)); });
      });
    } else {
      var k = lb.key;
      D.agents.slice().sort(function (x, y) {
        var a = cfg.rows[x.id][k], b = cfg.rows[y.id][k];
        if (a === null && b === null) return 0;
        if (a === null) return 1;
        if (b === null) return -1;
        return lb.desc ? b - a : a - b;
      }).forEach(function (a) { tbody.appendChild(row(a)); });
    }
    tableEl.appendChild(tbody);
    noteEl.textContent = cfg.note;
    Array.prototype.forEach.call(document.querySelectorAll("#lb-suites button"), function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-suite") === lb.suite ? "true" : "false");
    });
  }

  if (tableEl) {
    Array.prototype.forEach.call(document.querySelectorAll("#lb-suites button"), function (b) {
      b.addEventListener("click", function () { lb.suite = b.getAttribute("data-suite"); lb.key = null; lb.desc = true; renderBoard(); });
    });
    renderBoard();
  }

  /* ---------------------------------------------------------------- stage gap chart */
  var chartEl = document.getElementById("gap-chart");
  function renderGap() {
    var W = Math.round(chartEl.clientWidth);
    if (!W || W === renderGap.W) return;
    renderGap.W = W;
    while (chartEl.firstChild) chartEl.removeChild(chartEl.firstChild);
    var narrow = W < 560;
    var LEFT = narrow ? 142 : 168, RIGHT = 14, TOPPAD = 30, ROW = 34, GH = 34;
    var live = B.live.rows, del = B.delivery.rows;
    var groups = [["direct", "Direct agents"], ["delegated", "Delegated agents"]].map(function (g) {
      return { label: g[1], agents: D.agents.filter(function (a) { return a.type === g[0]; })
        .sort(function (x, y) { return live[y.id][0] - live[x.id][0]; }) };
    });
    var H = TOPPAD + groups.reduce(function (s, g) { return s + GH + g.agents.length * ROW; }, 0) + 8;
    var svg = sv("svg", { viewBox: "0 0 " + W + " " + H, role: "group",
      "aria-label": "Dumbbell chart of live tool calling accuracy against result delivery accuracy for each agent. The table below lists every value." });
    var X = function (v) { return LEFT + v / 100 * (W - LEFT - RIGHT); };
    [0, 25, 50, 75, 100].forEach(function (v) {
      svg.appendChild(sv("line", { x1: X(v), x2: X(v), y1: TOPPAD - 8, y2: H - 6, stroke: "#EDEFF6", "stroke-width": 1 }));
      if (narrow && v % 50) return;  /* on a phone only 0, 50 and 100% are labelled, so the labels never touch */
      var t = sv("text", { x: X(v), y: 14, "text-anchor": v === 100 ? "end" : v === 0 ? "start" : "middle",
        "font-family": FONT, "font-size": "12", fill: "#636988", style: TNUM });
      t.textContent = v === 100 ? "100%" : String(v);
      svg.appendChild(t);
    });
    var tip = el("div", "tip");
    var y = TOPPAD;
    groups.forEach(function (g) {
      var gl = sv("text", { x: 0, y: y + 22, "font-family": FONT, "font-size": narrow ? "10.5" : "11.5", "font-weight": "700", "letter-spacing": narrow ? ".6" : "1", fill: "#636988" });
      gl.textContent = g.label.toUpperCase();
      svg.appendChild(gl);
      y += GH;
      g.agents.forEach(function (a) {
        var cy = y + ROW / 2, l = live[a.id][0], d = del[a.id][0];
        var gEl = sv("g", { tabindex: "0", role: "img", "aria-label": a.name + ": live tool calling " + l.toFixed(1) + "%, result delivery " + d.toFixed(1) + "%" });
        gEl.style.outline = "none";
        var hit = sv("rect", { x: 0, y: y, width: W, height: ROW, fill: "transparent" });
        gEl.appendChild(hit);
        var name = sv("text", { x: 0, y: cy + 5, "font-family": FONT, "font-size": narrow ? "13" : "14.5", "font-weight": "500", fill: "#1D2142" });
        name.textContent = a.name;
        gEl.appendChild(name);
        gEl.appendChild(sv("line", { x1: X(Math.min(l, d)), x2: X(Math.max(l, d)), y1: cy, y2: cy, stroke: "#D3D7E4", "stroke-width": 2, "stroke-linecap": "round" }));
        var nudge = Math.abs(X(l) - X(d)) < 13 ? 4.5 : 0;
        gEl.appendChild(sv("circle", { cx: X(l), cy: cy - nudge, r: 6, fill: COLORS.stage1, stroke: "#fff", "stroke-width": 2 }));
        gEl.appendChild(sv("circle", { cx: X(d), cy: cy + nudge, r: 6, fill: COLORS.stage2, stroke: "#fff", "stroke-width": 2 }));
        var show = function () {
          hit.setAttribute("fill", "#F6F7FB");
          while (tip.firstChild) tip.removeChild(tip.firstChild);
          tip.appendChild(el("div", "nm", a.name));
          [["Live tool calling", l, COLORS.stage1], ["Result delivery", d, COLORS.stage2]].forEach(function (r) {
            var rr = el("div", "r"), k = el("i"); k.style.background = r[2];
            rr.appendChild(k); rr.appendChild(document.createTextNode(r[0])); rr.appendChild(el("b", "", r[1].toFixed(1) + "%"));
            tip.appendChild(rr);
          });
          var tx = Math.min(W - 190, Math.max(0, X(Math.max(l, d)) + 14));
          tip.style.left = tx + "px"; tip.style.top = (cy - 34) + "px"; tip.style.opacity = "1";
        };
        var hide = function () { hit.setAttribute("fill", "transparent"); tip.style.opacity = "0"; };
        gEl.addEventListener("pointerenter", show); gEl.addEventListener("pointerleave", hide);
        gEl.addEventListener("focus", show); gEl.addEventListener("blur", hide);
        svg.appendChild(gEl);
        y += ROW;
      });
    });
    chartEl.appendChild(svg);
    chartEl.appendChild(tip);
  }
  if (chartEl) {
    renderGap();
    if ("ResizeObserver" in window) new ResizeObserver(function () { renderGap(); }).observe(chartEl);
    else window.addEventListener("resize", renderGap);
  }

  keepNames(document.querySelector("main"));
})();
