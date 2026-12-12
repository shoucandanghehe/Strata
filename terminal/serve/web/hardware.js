// Hardware on the Monitor tab. Only the readings change on a poll; keep the chart toggle and focus.
"use strict";
const StrataHardware = (() => {
  // Power and temperature averages (#4968): a sample is taken at each poll while the server is working (queued, reading or generating;
  // idle time is left out) and weighs the seconds since the poll before it, at most HW_GAP_S, so a page that polled less often (a
  // background tab, another tab of this page) neither drops that time nor lets one sample stand for minutes. A new totals window or
  // another model starts the averages afresh. They cover what this page has watched, and their tooltip says how long that was.
  const HW_GAP_S = 2;
  let hwWin = [], hwKey = null, hwLast = null;
  function hwAverages(samples) {
    let secs = 0, pw = 0, ps = 0;
    const cols = samples.reduce((n, s) => Math.max(n, s.t.length), 0), tw = Array(cols).fill(0), ts = Array(cols).fill(0);
    for (const s of samples) {
      secs += s.w;
      if (s.p != null) { pw += s.w; ps += s.w * s.p; }
      s.t.forEach((x, c) => { if (x != null) { tw[c] += s.w; ts[c] += s.w * x; } });
    }
    return {seconds: secs, power: pw ? ps / pw : null, temps: tw.map((w, c) => (w ? ts[c] / w : null))};
  }
  function hwSample(win, last, now, hw, working) {
    const w = last == null ? 1 : Math.min(Math.max(now - last, 0), HW_GAP_S);
    if (!working || !w) return win;
    const g = [...(hw.gpus || [])].sort((a, b) => (a.index || 0) - (b.index || 0));
    if (!g.length && hw.gpu_power == null) return win;
    win.push({w, t: g.map((x) => x.temp), p: hw.gpu_power, names: g.map((x) => x.name)});
    return win.length > 21600 ? win.slice(-18000) : win;
  }
  function spanText(s) {
    if (s < 90) return tr("monitor.hwSeconds", "{n} s", {n: fmt(s)});
    if (s < 5400) return tr("monitor.hwMinutes", "{n} min", {n: fmt(s / 60)});
    return tr("monitor.hwHours", "{n} h", {n: fmt(s / 3600, 1)});
  }
  function sampleHw(hw, working, key) {
    const now = Date.now() / 1000;
    if (hwKey !== key) { hwWin = []; hwKey = key; hwLast = null; }
    hwWin = hwSample(hwWin, hwLast, now, hw, working);
    hwLast = now;
    const avg = hwAverages(hwWin), span = spanText(avg.seconds);
    const power = $("sr-power"), temp = $("sr-temp");
    power.textContent = avg.power == null ? "" : tr("monitor.hwAvgPower", "avg {n} W", {n: fmt(avg.power)});
    power.title = avg.power == null ? "" : tr("monitor.hwPowerHint", "Average power while the server was working, over the {span} this page has watched. Idle time is left out.", {span});
    const any = avg.temps.some((x) => x != null);
    temp.textContent = any ? tr("monitor.hwAvgTemp", "avg {n} °C", {n: avg.temps.map((x) => fmt(x)).join(" / ")}) : "";
    const names = hwWin.length ? hwWin[hwWin.length - 1].names : [];
    const detail = avg.temps.map((x, i) => (x == null || !names[i] ? null : `${names[i]}: ${fmt(x)} °C`)).filter(Boolean).join(" · ");
    temp.title = any ? (detail ? detail + "\n" : "") + tr("monitor.hwTempHint", "Average temperature of each card while the server was working, over the {span} this page has watched. Idle time is left out.", {span}) : "";
  }

  function spark(values, max) {
    // Break the path at missing samples: a sensor going offline is not a zero reading.
    if (!values || values.length < 2) return "";
    const top = Math.max(max || 0, ...values, 1);
    let line = "", area = "", start = null;
    values.forEach((v, i) => {
      if (v == null) return;
      const x = (100 * i / (values.length - 1)).toFixed(2);
      if (start == null) start = x;
      const point = (x === start ? "M" : "L") + x + "," + (30 - v / top * 26).toFixed(2);
      line += point;
      area += point;
      if (values[i + 1] == null) {
        area += "L" + x + ",32L" + start + ",32Z";
        start = null;
      }
    });
    return line ? `<svg class="st-metric__spark" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
      <path fill="currentColor" opacity=".12" d="${area}"/><path fill="none" stroke="currentColor" d="${line}"
      stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>` : "";
  }

  function layout() {
    $("hardware").innerHTML = `<div class="hw-heading">
      <strong id="hw-title"></strong><span id="hw-name"></span><span id="hw-cache"></span>
    </div><div class="hw-grid" id="hw-values">${["gpu", "vram", "temp", "power", "pcie", "cpu", "ram", "disk"].map((key) => `
      <div class="hw-cell"><span class="st-metric__label" id="ml-${key}"></span>
        <span class="st-metric__value" id="mv-${key}"></span>
        <div id="bar-${key}" class="hw-meter" hidden></div>
        <span class="hw-sub" id="ms-${key}"></span>
        ${key === "power" || key === "temp" ? `<span class="hw-sub" id="sr-${key}"></span>` : ""}</div>`).join("")}</div>
    <details id="hw-trends"><summary id="hw-toggle"></summary><div class="hw-grid" id="hw-charts"></div></details>`;
  }

  function render(m) {
    const hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {}, live = m.live || {};
    if (!$("hardware").firstElementChild) layout();
    $("hw-title").textContent = tr("monitor.hwTitle", "Hardware");
    $("hw-name").textContent = st.gpu_name || "";
    const slots = eng.expert_slots == null ? "–" : fmt(eng.expert_slots);
    const cache = eng.expert_cache_mib == null ? "–" : gb(eng.expert_cache_mib * 1048576) + " GB";
    $("hw-cache").textContent = tr("monitor.hwCache", "Experts in VRAM: {slots} · {cache}", {slots, cache});
    $("hw-toggle").textContent = tr("monitor.hwTrends", "Hardware charts");

    const multi = hw.gpus?.length > 1;
    const per = (f) => hw.gpus.map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
    const limit = (n) => tr("monitor.hwLimit", "of {n} W limit", {n: fmt(n)});
    const lanes = (w, max) => !w ? "" : max > w ? tr("monitor.hwLanes", "x{w} of x{max}", {w, max}) : `x${w}`;
    const link = pcieLink(hw);
    const width = lanes(link.width, link.card == null ? hw.gpu_pcie_width_max : hw.gpu_pcie_bottleneck.width_max);
    const rx = hw.gpu_pcie_rx_mb;
    const pcie = [];
    if (multi) pcie.push(per((g) => {
      const gen = g.pcie_gen_max || g.pcie_gen;
      return gen ? `Gen${gen} ${lanes(g.pcie_width, g.pcie_width_max)}` : "–";
    }));
    if (rx != null) {
      const rate = fmt(rx, rx < 10 ? 1 : 0) + " MB/s";
      pcie.push(multi ? tr("monitor.hwRxTotal", "{rate} total", {rate}) : tr("monitor.hwRx", "to GPU {rate}", {rate}));
    }
    if (!multi && link.cur && link.cur < link.gen) pcie.push(tr("monitor.hwIdle", "idle Gen{gen}", {gen: link.cur}));

    const charts = [];
    function metric(key, glyph, label, value, unit, sub, history, max, hint = "") {
      const why = value == null && !multi && !sub && st.gpu_note && ["gpu", "vram", "temp", "power", "pcie"].includes(key) ? st.gpu_note : "";
      const heading = $(`ml-${key}`), note = $(`ms-${key}`);
      heading.title = hint;
      heading.innerHTML = icon(glyph, "st-icon st-icon--sm") + esc(label);
      $(`mv-${key}`).innerHTML = value == null ? "–" : esc(value) + (unit ? `<small>${esc(unit)}</small>` : "");
      note.title = why;
      note.textContent = why ? tr("monitor.hwUnavailable", "not available") : sub;
      if (history) charts.push({key, label: key === "pcie" ? tr("monitor.hwRxChart", "PCIe to GPU (MB/s)") : label, history, max});
    }
    metric("gpu", "gpu", tr("monitor.hwLoad", "GPU load"), hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
      multi ? per((g) => g.util == null ? "–" : fmt(g.util) + "%") : "", h.gpu_util, 100,
      tr("monitor.hwLoadHint", "Share of the time the GPU had work to do. It does not say how much of its compute is in use."));
    metric("vram", "layers", tr("monitor.hwVram", "VRAM"), hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used),
      hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
      multi ? per((g) => g.mem_used == null ? "–" : gb(g.mem_used) + " GB") : "", h.gpu_mem_used, hw.gpu_mem_total);
    metric("temp", "thermometer", tr("monitor.hwTemp", "GPU temp"), hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C",
      multi ? per((g) => g.temp == null ? "–" : fmt(g.temp) + "°") : "", h.gpu_temp, 90);
    metric("power", "bolt", tr("monitor.hwPower", "Power"), hw.gpu_power == null ? null : fmt(hw.gpu_power), "W",
      multi ? per((g) => g.power == null ? "–" : fmt(g.power) + " W" + (g.power_limit ? " " + limit(g.power_limit) : ""))
            : hw.gpu_power != null && hw.gpu_power_limit ? limit(hw.gpu_power_limit) : "", h.gpu_power, hw.gpu_power_limit);
    metric("pcie", "link", tr("monitor.hwPcie", "PCIe"), link.gen ? `Gen${link.gen}` : null, width, pcie.join(" · "), h.gpu_pcie_rx_mb);
    const cpu = [];
    if (st.cores) cpu.push(tr("monitor.hwCores", "{n} cores", {n: fmt(st.cores)}));
    if (st.threads) cpu.push(tr("monitor.hwThreads", "{n} threads", {n: fmt(st.threads)}));
    metric("cpu", "cpu", tr("monitor.hwCpu", "CPU"), hw.cpu == null ? null : fmt(hw.cpu), "%", cpu.join(" · "), h.cpu, 100);
    metric("ram", "memory", tr("monitor.hwRam", "RAM"), hw.ram_used == null ? null : gb(hw.ram_used),
      hw.ram_total ? `/ ${gb(hw.ram_total, 0)} GB` : "GB", "", h.ram_used, hw.ram_total);
    const r = hw.disk_read_mb, w = hw.disk_write_mb;
    const disk = (v) => v >= 1000 ? fmt(v / 1024, 2) : fmt(v, v < 10 ? 1 : 0);
    const unit = (v) => v >= 1000 ? "GB/s" : "MB/s";
    metric("disk", "disk", tr("monitor.hwRead", "Disk read"), r == null ? null : disk(r), unit(r),
      r == null && w == null && !st.psutil ? tr("monitor.hwPsutil", "needs psutil (setup installs it)") :
      tr("monitor.hwWrite", "write {rate}", {rate: w == null ? "–" : disk(w) + " " + unit(w)}), h.disk_read_mb);
    for (const [name, value, capacity] of [["gpu", hw.gpu_util, 100], ["vram", hw.gpu_mem_used, hw.gpu_mem_total],
        ["cpu", hw.cpu, 100], ["ram", hw.ram_used, hw.ram_total], ["power", hw.gpu_power, hw.gpu_power_limit]]) {
      const bar = $(`bar-${name}`);
      bar.hidden = value == null || !capacity;
      if (!bar.hidden) bar.style.width = `${Math.min(100, 100 * value / capacity)}%`;
    }
    $("mv-ram").classList.toggle("hw-high", !!hw.ram_total && hw.ram_used > .92 * hw.ram_total);
    sampleHw(hw, !!live.state && live.state !== "idle" && live.state !== "unloaded", `${m.totals?.since}|${eng.model || ""}`);
    const trends = $("hw-trends");
    trends.ontoggle = () => {
      if (!trends.open) return;
      $("hw-charts").innerHTML = charts.map(({key, label, history, max}) =>
        `<div class="hw-cell hw-${key}"><span class="st-metric__label">${esc(label)}</span>${spark(history, max) || "–"}</div>`).join("");
    };
    if (trends.open) trends.ontoggle();
  }
  return {render};
})();
