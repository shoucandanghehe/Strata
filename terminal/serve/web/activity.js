// The Monitor follows request IDs across lane changes. Its charts use one server clock, including idle gaps.
"use strict";
const StrataActivity = (() => {
  const phases = {queued: "Queued", reading: "Prefill", decoding: "Decode", paused: "Paused", parked: "Parked", earlier: "Earlier"};
  const trends = [
    ["decode_tok_s", "Total decode", "t/s", 1, "The sum of the live decode rates."],
    ["stream_tok_s", "Per stream", "t/s", 1, "Mean across requests currently decoding."],
    ["prefill_tok_s", "Total prefill", "t/s", 0, "New prompt tokens per second across readers. Cached tokens are excluded."],
    ["active_requests", "Active", "", 0, "Requests reading or decoding. Waiting and suspended requests are separate."],
    ["ttft_p50_s", "TTFT P50", "s", 2, "Median time from entering the queue to the first engine token."],
    ["ttft_p95_s", "TTFT P95", "s", 2, "95th percentile of time to the first engine token, including queue time."],
  ];
  let selected = null, cursor = null;
  const duration = s => s == null ? "–" : s < 1 ? `${fmt(s * 1000)} ms` : `${fmt(s, 2)} s`;
  const clock = t => new Date(t * 1000).toLocaleTimeString([], {hour12: false});

  function drawTrends(live, history, hw, counts) {
    const times = history.sample_s || [];
    const start = times[0], end = times.at(-1);
    const x = i => end > start ? 100 * (times[i] - start) / (end - start) : 100;
    const chart = $("trends");
    if (!chart.children.length) {
      chart.innerHTML = trends.map(([key, label, unit, , hint]) =>
        `<div class="trend" title="${hint}"><span class="muted">${label}</span>
         <div><strong id="trend-${key}"></strong> <span class="muted small">${unit}</span></div>
         <svg viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true"><path vector-effect="non-scaling-stroke"/><line y2="32"/></svg></div>`).join("");
    }
    const current = {decode_tok_s: live.decode_tok_s, prefill_tok_s: live.prefill_tok_s,
      stream_tok_s: counts.decoding ? live.decode_tok_s / counts.decoding : null,
      active_requests: counts.reading + counts.decoding, ttft_p50_s: hw.ttft_p50_s, ttft_p95_s: hw.ttft_p95_s};
    const sample = () => {
      const i = cursor == null ? -1 : times.indexOf(cursor);
      if (i < 0) cursor = null;
      const stamp = i >= 0 ? clock(times[i]) : "Live";
      const span = times.length > 1 ? ` · ${clock(start)} – ${clock(end)}` : "";
      const count = i >= 0 ? history.ttft_count[i] : hw.ttft_count;
      $("trend-time").textContent = `${stamp}${span} · TTFT: ${fmt(count)} ${count === 1 ? "sample" : "samples"}`;
      trends.forEach(([key, , , precision], j) => {
        $("trend-" + key).textContent = fmt(i < 0 ? current[key] : history[key][i], precision);
        const line = chart.children[j].querySelector("line");
        line.style.display = i < 0 ? "none" : "";
        if (i >= 0) line.setAttribute("transform", `translate(${x(i)} 0)`);
      });
    };
    trends.forEach(([key], j) => {
      const values = history[key] || [], peak = Math.max(...values, 0);
      let path = "";
      values.forEach((value, i) => {
        if (value == null) return;
        const y = peak ? 30 - 27 * value / peak : 30;
        path += `${values[i - 1] == null ? "M" : "L"}${x(i).toFixed(2)},${y.toFixed(2)}`;
      });
      chart.children[j].querySelector("path").setAttribute("d", path);
    });
    chart.onpointermove = chart.onpointerdown = e => {
      const svg = e.target.closest("svg");
      if (!svg || !times.length) return;
      const box = svg.getBoundingClientRect(), at = start + (end - start) * (e.clientX - box.left) / box.width;
      cursor = times.reduce((a, b) => Math.abs(b - at) < Math.abs(a - at) ? b : a);
      sample();
    };
    chart.onpointerleave = () => { cursor = null; sample(); };
    chart.onkeydown = e => {
      if (e.key === "Escape") cursor = null;
      else if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
        const i = cursor == null ? times.length : times.indexOf(cursor);
        cursor = times[Math.max(0, i + (e.key === "ArrowLeft" ? -1 : 1))] ?? null;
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
      const label = `${resumed ? "Resumed · " : ""}${phases[state]} ${duration(seconds)}`;
      return detail ? `<span class="phase ${state}">${label}</span>`
                    : `<span class="${state}" style="flex-grow:${seconds * 1000}" title="${label}"></span>`;
    }).join("");
  }

  function requestRow(r) {
    const read = r.state === "reading" && r.position != null;
    const prompt = read ? `${fmt(r.position)} / ${fmt(r.prompt_tokens)}` : fmt(r.prompt_tokens);
    const progress = read && r.prompt_tokens ? `<div class="read-track"><div style="width:${100 * r.position / r.prompt_tokens}%"></div></div>` : "";
    return `<tr><td><button type="button" class="request-link" data-request="${esc(r.id)}" aria-expanded="${selected === r.id}">${esc(r.id)}</button></td>
      <td><span class="phase ${r.state}">${phases[r.state]}</span></td><td><div class="phase-track">${timeline(r, false)}</div></td>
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
      $("pool-used").textContent = `${fmt(used)} / ${fmt(pool.cells)} cells`;
      const parts = pool.shared == null ? [["Used", used, "used"]] :
        [["Shared prefix", pool.shared, "shared"], ["Private", pool.private, "used"],
         ["Retained", used - pool.shared - pool.private, "retained"]];
      parts.push(["Free", pool.free, "free"]);
      $("pool-track").innerHTML = parts.map(([, n, cls]) => `<span class="${cls}" style="flex-grow:${n}"></span>`).join("");
      $("pool-counts").innerHTML = parts.map(([name, n, cls]) => `<span class="phase ${cls}">${name} <b>${fmt(n)}</b></span>`).join("");
      $("pool-counts").title = "Shared blocks count once. Private includes the writable suffixes of active and suspended requests. Retained cells belong to the cache or main session.";
      const disk = [];
      if (cache?.disk_on) disk.push(`SSD reads: ${fmt(cache.disk_reads)}`);
      if (cache?.disk_read_ms != null) disk.push(`Last read: ${fmt(cache.disk_read_tokens)} tokens in ${fmt(cache.disk_read_ms, 1)} ms`);
      if (cache?.disk_restore_ms != null) disk.push(`Last restore: ${fmt(cache.disk_restore_tokens)} tokens in ${fmt(cache.disk_restore_ms, 1)} ms`);
      $("pool-disk").textContent = disk.join(" · ");
    }
    $("window-card").hidden = !w && live.batch_rows == null;
    $("window-budget").textContent = live.batch_rows != null ? `Budget: ${fmt(live.batch_rows)} rows` : "";
    if (!w) {
      $("window-data").textContent = "No decode windows reported yet.";
      return;
    }
    const items = [
      ["Last batch", `${fmt(w.last_requests)} streams · ${fmt(w.last_rows)} rows`],
      ["Mean batch", `${fmt(w.request_steps / w.windows, 1)} streams · ${fmt(w.rows / w.windows, 1)} rows`],
      ["DFlash2 accepted", w.df2_offered ? `${fmt(100 * w.df2_accepted / w.df2_offered, 1)}%` : "–"],
      ["Accepted / proposal round", w.df2_steps ? `${fmt(w.df2_accepted / w.df2_steps, 2)} tokens` : "–"],
    ];
    $("window-data").innerHTML = items.map(([name, value]) => `<div><span class="muted small">${name}</span><b>${value}</b></div>`).join("");
    $("window-data").title = `${fmt(w.windows)} decode windows since engine start. DFlash2: ${fmt(w.df2_accepted)} / ${fmt(w.df2_offered)} draft tokens accepted in ${fmt(w.df2_steps)} rounds, excluding lookup and base tokens.`;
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
      `<span class="phase ${state}">${fmt(count)} ${phases[state]}</span>`).join("") || "Idle";
    const detail = rows.find(r => r.id === selected) || requests.find(r => r.id === selected);
    if (!detail) selected = null;
    $("traffic-wrap").hidden = !rows.length;
    $("traffic-body").innerHTML = rows.map(requestRow).join("");
    $("request-detail").hidden = !detail;
    if (detail) {
      $("request-name").textContent = `${detail.id} · TTFT ${duration(detail.ttft_s)} · ${duration(detail.elapsed_s)} elapsed`;
      $("request-phases").innerHTML = timeline(detail, true);
    }
    return detail?.state ? detail : rows[0];
  }

  document.getElementById("view-monitor").addEventListener("click", e => {
    const link = e.target.closest("[data-request]");
    if (!link && !e.target.closest("#request-close")) return;
    selected = link && selected !== link.dataset.request ? link.dataset.request : null;
    render(lastMetrics);
    if (selected) $("request-detail").scrollIntoView({block: "nearest"});
  });
  return {render: renderActivity};
})();
