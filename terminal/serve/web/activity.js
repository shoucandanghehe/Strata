// The Monitor follows request IDs across lane changes. Its charts use one server clock, including idle gaps.
"use strict";
const StrataActivity = (() => {
  const phases = {
    get queued() { return tr("monitor.queued", "Queued"); },
    get reading() { return tr("monitor.reading", "Prefill"); },
    get decoding() { return tr("monitor.decoding", "Decode"); },
    get paused() { return tr("monitor.paused", "Paused"); },
    get parked() { return tr("monitor.park", "Parked"); },
    get earlier() { return tr("monitor.earlier", "Earlier"); },
  };
  const trends = () => [
    ["decode_tok_s", tr("monitor.trendDecode", "Total decode"), "t/s", 1,
      tr("monitor.trendDecodeHint", "Sum of the rates of all requests currently decoding.")],
    ["stream_tok_s", tr("monitor.trendStream", "Per stream"), "t/s", 1,
      tr("monitor.trendStreamHint", "Total decode divided by the number of decoding streams. Samples with no decoding streams are excluded.")],
    ["prefill_tok_s", tr("monitor.trendPrefill", "Total prefill"), "t/s", 0,
      tr("monitor.trendPrefillHint", "Sum of each reader’s average rate: new tokens read divided by time since entering the engine, including waits and cache restoration. Reused tokens are excluded.")],
    ["active_requests", tr("monitor.trendActive", "Active"), "", 0,
      tr("monitor.trendActiveHint", "Requests reading or decoding. Waiting and suspended requests are excluded.")],
    ["ttft_p50_s", tr("monitor.trendP50", "TTFT P50"), "s", 2,
      tr("monitor.trendP50Hint", "At each sample, the median time to the first engine token for recent requests, including queue time.")],
    ["ttft_p95_s", tr("monitor.trendP95", "TTFT P95"), "s", 2,
      tr("monitor.trendP95Hint", "At each sample, the 95th percentile of time to the first engine token for recent requests, including queue time.")],
  ];
  let selected = null, cursor = null;
  const duration = s => s == null ? "–" : s < 1 ? `${fmt(s * 1000)} ms` : `${fmt(s, 2)} s`;
  const clock = t => new Date(t * 1000).toLocaleTimeString([], {hour12: false});

  function drawTrends(live, history, hw, counts) {
    const times = history.sample_s || [];
    const stamps = times.filter(t => t != null);
    const start = stamps[0], end = stamps.at(-1);
    const x = i => end > start ? 100 * (times[i] - start) / (end - start) : 100;
    const chart = $("trends"), modes = $("trend-mode"), metrics = trends();
    const mode = modes.querySelector("[aria-pressed=true]").dataset.mode;
    modes.onclick = e => {
      const choice = e.target.closest("button[data-mode]");
      if (!choice || choice.dataset.mode === mode) return;
      for (const button of modes.children) button.setAttribute("aria-pressed", button === choice);
      drawTrends(live, history, hw, counts);
    };
    if (chart.lang !== StrataI18n.lang) {
      chart.lang = StrataI18n.lang;
      chart.innerHTML = metrics.map(([key, label, unit, , hint]) =>
        `<div class="trend" title="${esc(hint)}"><span class="muted">${esc(label)}</span>
         <div><strong id="trend-${key}"></strong> <span class="muted small">${unit}</span></div>
         <svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke"/><line y2="32"/></svg>
         <span class="trend-count muted small"></span></div>`).join("");
    }
    const current = {decode_tok_s: live.decode_tok_s, prefill_tok_s: live.prefill_tok_s,
      stream_tok_s: counts.decoding && live.decode_tok_s != null ? live.decode_tok_s / counts.decoding : null,
      active_requests: counts.reading + counts.decoding, ttft_p50_s: hw.ttft_p50_s, ttft_p95_s: hw.ttft_p95_s};

    // Running means and peaks start at the left edge. A missing rate is not a zero.
    const series = metrics.map(([key, , , precision], j) => {
      const card = chart.children[j], valid = [];
      let n = 0, total = 0, high = 0;
      const values = times.map((time, i) => {
        if (time == null) return null;
        const v = history[key]?.[i] ?? null;
        if (mode === "live") return v;
        if (v != null) {
          n++;
          total += v;
          high = Math.max(high, v);
        }
        valid[i] = n;
        return !n ? null : mode === "mean" ? total / n : high;
      });
      const peak = Math.max(...values, 0);
      let path = "";
      values.forEach((value, i) => {
        if (value == null) return;
        const y = peak ? 30 - 27 * value / peak : 30;
        const point = `${x(i).toFixed(2)},${y.toFixed(2)}`;
        path += values[i - 1] == null ? `M${point}h0` : `L${point}`;
      });
      card.querySelector("path").setAttribute("d", path);
      return {key, precision, card, values, valid};
    });
    const sample = () => {
      const i = cursor == null ? -1 : times.indexOf(cursor);
      if (i < 0) cursor = null;
      const at = i < 0 ? times.lastIndexOf(end) : i;
      const n = mode === "live" || i < 0 ? stamps.length : stamps.indexOf(cursor) + 1;
      const stamp = mode === "mean" ? tr("monitor.trendRunningMean", "Running mean")
        : mode === "peak" ? tr("monitor.trendRunningPeak", "Running peak")
        : i < 0 ? tr("monitor.trendLive", "Live") : tr("monitor.trendAt", "At {time}", {time: clock(cursor)});
      const span = n ? tr("monitor.trendRange", "{start} – {end} · Samples: {n}",
        {start: clock(start), end: clock(mode === "live" ? end : times[at]), n}) : tr("monitor.trendEmpty", "No history samples");
      const count = i < 0 ? hw.ttft_count : history.ttft_count?.[i];
      const ttft = mode === "live" ? " · " + tr("monitor.trendTtftCount", "TTFT requests: {n}", {n: fmt(count)}) : "";
      $("trend-time").textContent = `${stamp} · ${span}${ttft}`;
      series.forEach(({key, precision, card, values, valid}) => {
        const value = mode === "live" && i < 0 ? current[key] : values[at];
        $("trend-" + key).textContent = fmt(value, mode === "mean" ? Math.max(1, precision) : precision);
        card.querySelector(".trend-count").textContent = mode !== "live" && n
          ? tr("monitor.trendCoverage", "Samples used: {used}/{n}", {used: valid[at], n}) : "";
        const line = card.querySelector("line");
        line.style.display = i < 0 ? "none" : "";
        if (i >= 0) line.setAttribute("transform", `translate(${x(i)} 0)`);
      });
    };
    chart.onpointermove = chart.onpointerdown = e => {
      const svg = e.target.closest("svg");
      if (!svg || !stamps.length) return;
      const box = svg.getBoundingClientRect(), at = start + (end - start) * (e.clientX - box.left) / box.width;
      cursor = stamps.reduce((a, b) => Math.abs(b - at) < Math.abs(a - at) ? b : a);
      sample();
    };
    chart.onpointerleave = () => { cursor = null; sample(); };
    chart.onkeydown = e => {
      if (e.key === "Escape") cursor = null;
      else if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
        const pos = cursor == null ? stamps.length : stamps.indexOf(cursor);
        cursor = stamps[Math.max(0, pos + (e.key === "ArrowLeft" ? -1 : 1))] ?? null;
      } else return;
      e.preventDefault();
      sample();
    };
    sample();
  }

  function timeline(r, detail) {
    const events = r.timeline[0].at_s > 0 ? [{state: "earlier", at_s: 0}, ...r.timeline] : r.timeline;
    return events.map(({state, at_s}, i) => {
      const seconds = (events[i + 1]?.at_s ?? r.elapsed_s) - at_s;
      const resumed = ["paused", "parked"].includes(events[i - 1]?.state) && ["reading", "decoding"].includes(state);
      const label = esc(`${resumed ? tr("monitor.resumed", "Resumed") + " · " : ""}${phases[state]} ${duration(seconds)}`);
      return detail ? `<span class="phase ${state}">${label}</span>`
                    : `<span class="${state}" style="flex-grow:${seconds * 1000}" title="${label}"></span>`;
    }).join("");
  }

  function requestRow(r) {
    const read = r.state === "reading" && r.position != null;
    const prompt = read ? `${fmt(r.position)} / ${fmt(r.prompt_tokens)}` : fmt(r.prompt_tokens);
    const progress = read && r.prompt_tokens ? `<div class="read-track"><div style="width:${100 * r.position / r.prompt_tokens}%"></div></div>` : "";
    return `<tr><td><button type="button" class="request-link" data-request="${esc(r.id)}" aria-expanded="${selected === r.id}">${esc(r.id)}</button></td>
      <td><span class="phase ${r.state}">${esc(phases[r.state])}</span></td><td><div class="phase-track">${timeline(r, false)}</div></td>
      <td>${prompt}${progress}</td><td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.generated)}</td>
      <td class="num">${r.state === "reading" ? fmt(r.prefill_tok_s) : "–"}</td>
      <td class="num">${r.state === "decoding" ? fmt(r.tok_s, 1) : "–"}</td>
      <td class="num">${duration(r.ttft_s)}</td><td class="num">${duration(r.elapsed_s)}</td></tr>`;
  }

  function drawResources(live, cache) {
    const pool = live.kv_pool, w = live.decode_windows;
    $("resources").hidden = !pool && !w && live.batch_rows == null;
    $("pool-card").hidden = !pool;
    if (pool) {
      const used = pool.cells - pool.free;
      $("pool-used").textContent = tr("monitor.cells", "{used} / {total} cells", {used: fmt(used), total: fmt(pool.cells)});
      const parts = pool.shared == null ? [[tr("monitor.used", "Used"), used, "used"]] :
        [[tr("monitor.shared", "Shared prefix"), pool.shared, "shared"], [tr("monitor.private", "Private"), pool.private, "used"],
         [tr("monitor.retained", "Retained"), used - pool.shared - pool.private, "retained"]];
      parts.push([tr("monitor.free", "Free"), pool.free, "free"]);
      $("pool-track").innerHTML = parts.map(([, n, cls]) => `<span class="${cls}" style="flex-grow:${n}"></span>`).join("");
      $("pool-counts").innerHTML = parts.map(([name, n, cls]) => `<span class="phase ${cls}">${esc(name)} <b>${fmt(n)}</b></span>`).join("");
      $("pool-counts").title = tr("monitor.poolHint", "Shared blocks count once. Private blocks belong to one request. Retained blocks belong to the cache or main session.");
      const disk = [];
      if (cache?.disk_on) disk.push(tr("monitor.ssdReads", "SSD reads: {n}", {n: fmt(cache.disk_reads)}));
      if (cache?.disk_read_ms != null) disk.push(tr("monitor.lastRead", "Last read: {n} tokens in {ms} ms",
        {n: fmt(cache.disk_read_tokens), ms: fmt(cache.disk_read_ms, 1)}));
      if (cache?.disk_restore_ms != null) disk.push(tr("monitor.lastRestore", "Last restore: {n} tokens in {ms} ms",
        {n: fmt(cache.disk_restore_tokens), ms: fmt(cache.disk_restore_ms, 1)}));
      $("pool-disk").textContent = disk.join(" · ");
    }
    $("window-card").hidden = !w && live.batch_rows == null;
    $("window-budget").textContent = live.batch_rows != null ? tr("monitor.budget", "Budget: {n} rows", {n: fmt(live.batch_rows)}) : "";
    if (!w) {
      $("window-data").textContent = tr("monitor.noBatch", "Waiting for the first decode batch");
      $("window-data").title = "";
      return;
    }
    const size = (streams, rows) => tr("monitor.batchSize", "{streams} streams · {rows} rows", {streams, rows});
    const items = [
      [tr("monitor.lastBatch", "Last batch"), size(fmt(w.last_requests), fmt(w.last_rows))],
      [tr("monitor.meanBatch", "Mean batch"), size(fmt(w.request_steps / w.windows, 1), fmt(w.rows / w.windows, 1))],
      [tr("monitor.accepted", "DFlash2 accepted"), w.df2_offered ? `${fmt(100 * w.df2_accepted / w.df2_offered, 1)}%` : "–"],
      [tr("monitor.lengthMean", "Accepted / proposal round"), w.df2_steps ? `${fmt(w.df2_accepted / w.df2_steps, 2)} tokens` : "–"],
    ];
    $("window-data").innerHTML = items.map(([name, value]) => `<div><span class="muted small">${esc(name)}</span><b>${esc(value)}</b></div>`).join("");
    $("window-data").title = tr("monitor.batchHint", "{windows} decode windows. DFlash2 accepted {accepted} of {offered} drafts in {rounds} rounds, excluding lookup and base tokens.",
      {windows: fmt(w.windows), accepted: fmt(w.df2_accepted), offered: fmt(w.df2_offered), rounds: fmt(w.df2_steps)});
  }

  function renderActivity(m) {
    const {live, history, hardware, requests} = m;
    const rows = live.activity;
    $("workload").hidden = !rows;
    if (!rows) return null;
    const counts = {reading: 0, decoding: 0, queued: 0, parked: 0, paused: 0};
    for (const r of rows) counts[r.state]++;
    drawTrends(live, history, hardware, counts);
    drawResources(live, m.conversation_cache);
    $("traffic-counts").innerHTML = Object.entries(counts).filter(([, count]) => count).map(([state, count]) =>
      `<span class="phase ${state}">${fmt(count)} ${esc(phases[state])}</span>`).join("") || esc($("pill-text").textContent);
    const detail = rows.find(r => r.id === selected) || requests.find(r => r.id === selected);
    if (!detail) selected = null;
    $("traffic-wrap").hidden = !rows.length;
    $("traffic-body").innerHTML = rows.map(requestRow).join("");
    $("request-detail").hidden = !detail;
    if (detail) {
      $("request-name").textContent = tr("monitor.detail", "{id} · TTFT {first} · {elapsed} elapsed",
        {id: detail.id, first: duration(detail.ttft_s), elapsed: duration(detail.elapsed_s)});
      $("request-phases").innerHTML = timeline(detail, true);
      renderContext(detail, m.engine);
    }
  }

  document.getElementById("view-monitor").addEventListener("click", e => {
    const link = e.target.closest("tr")?.querySelector("[data-request]");
    if (!link && !e.target.closest("#request-close")) return;
    selected = link && selected !== link.dataset.request ? link.dataset.request : null;
    render(lastMetrics);
    if (selected) $("request-detail").scrollIntoView({block: "nearest"});
  });
  return {render: renderActivity};
})();
