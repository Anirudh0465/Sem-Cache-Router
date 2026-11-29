// Savings: the gateway's token counters, a with and without comparison, and two charts.
import {
  $, COLOURS, LABELS, addToLog, dollars, download, el, getJSON, mountHeader, number, pair, pct, priceOf,
  readLog, send, svg, toast,
} from "/static/js/common.js";

mountHeader("savings");

// --- totals -----------------------------------------------------------------

const ratioHistory = [];

function tile(value, label, className = "") {
  const node = el("div", `tile ${className}`);
  node.append(el("div", "big num", value), el("div", "label", label));
  return node;
}

async function refresh() {
  try {
    const m = await getJSON("/metrics");
    const billed = m.tokens_billed_total || 0, saved = m.tokens_saved_total || 0;
    const all = billed + saved;
    $("tiles").replaceChildren(
      tile(number(billed), "Tokens billed to the provider", "billed"),
      tile(number(saved), "Tokens saved by the cache", "saved"),
      tile(all ? pct(saved / all) : "-", "Share of tokens saved"),
      tile(pct(m.hit_ratio), "Requests served from cache"),
    );
    $("split").hidden = $("legend").hidden = all === 0;
    if (all) {
      const a = el("span", "a"), b = el("span", "b");
      a.style.width = `${(billed / all) * 100}%`;
      b.style.width = `${(saved / all) * 100}%`;
      $("split").replaceChildren(a, b);
    }
    ratioHistory.push(m.hit_ratio ?? null);
    if (ratioHistory.length > 60) ratioHistory.shift();
    drawRatio();
  } catch (error) {
    $("tiles").replaceChildren(el("span", "faint", "The gateway is not answering."));
  }
}

// --- with and without the cache ---------------------------------------------

function sideCard(node, title, result, extra) {
  node.replaceChildren(el("h3", "", title), el("div", "big num", `${result.ms} ms`));
  node.lastChild.style.cssText = "font-size:26px;font-weight:600;line-height:1.2";
  const list = el("dl");
  list.append(pair("Result", LABELS[result.status] || result.status, ""),
              pair("Billed", result.tokens ? `${number(result.tokens.billed)} tokens` : "-"));
  if (extra) list.append(extra);
  node.append(list);
}

async function compare(question) {
  const button = $("compare-go");
  button.disabled = true;
  $("compare-summary").textContent = "Comparing...";
  let cached = await send(question);
  if (cached.status === "miss") cached = await send(question);       // the second is the hit
  const direct = await send(question, { bypass: true });
  addToLog(cached);
  addToLog(direct);

  sideCard($("cmp-cache"), "Through the cache", cached,
           cached.tokens ? pair("Saved", `${number(cached.tokens.saved)} tokens`) : null);
  sideCard($("cmp-direct"), "Provider directly", direct);
  $("compare-result").hidden = false;

  const hit = cached.status === "exact_hit" || cached.status === "semantic_hit";
  if (hit && direct.tokens) {
    const times = direct.ms / Math.max(1, cached.ms);
    $("compare-summary").textContent =
      `The cache answered ${times >= 10 ? Math.round(times) : times.toFixed(1)} times faster and billed ` +
      `nothing; going direct billed ${number(direct.tokens.billed)} tokens. Time includes the trip to the gateway.`;
  } else {
    $("compare-summary").textContent = `The comparison did not complete: ${cached.answer || direct.answer}`;
  }
  button.disabled = false;
  refresh();
  drawLatency();
}

// --- charts -----------------------------------------------------------------

function drawLatency() {
  const samples = readLog().filter((r) => r.status !== "error").slice(-40);
  if (!samples.length) return;
  const width = 400, height = 150, left = 40, bottom = 18, top = 8;
  const plot = height - bottom - top;
  const max = Math.max(1000, ...samples.map((s) => s.ms));
  const y = (v) => top + plot - (Math.log10(Math.max(1, v)) / Math.log10(max)) * plot;
  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img",
                             "aria-label": "Latency of this browser's requests" });
  for (const tick of [1, 10, 100, 1000].filter((t) => t <= max)) {
    chart.append(svg("line", { class: "grid", x1: left, x2: width, y1: y(tick), y2: y(tick) }));
    chart.append(svg("text", { x: left - 4, y: y(tick) + 3, "text-anchor": "end" },
                     tick >= 1000 ? `${tick / 1000}s` : `${tick}ms`));
  }
  const slot = (width - left) / 40;
  samples.forEach((sample, index) => {
    const top_ = y(sample.ms);
    chart.append(svg("rect", { x: left + index * slot + 1, y: top_, width: Math.max(2, slot - 2),
                               height: Math.max(1, top + plot - top_), rx: 1,
                               fill: COLOURS[sample.status] || "var(--faint)" }));
  });
  $("latency-chart").replaceChildren(chart);
}

function drawRatio() {
  const points = ratioHistory.filter((p) => p !== null);
  if (points.length < 2) return;
  const width = 400, height = 150, left = 40, top = 8, bottom = 8;
  const plot = height - top - bottom;
  const step = (width - left) / Math.max(1, ratioHistory.length - 1);
  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img",
                             "aria-label": "Hit ratio over time" });
  for (const tick of [0, 0.5, 1]) {
    const yy = top + plot - tick * plot;
    chart.append(svg("line", { class: "grid", x1: left, x2: width, y1: yy, y2: yy }));
    chart.append(svg("text", { x: left - 4, y: yy + 3, "text-anchor": "end" }, `${tick * 100}%`));
  }
  const coordinates = ratioHistory.map((v, i) => (v === null ? null : [left + i * step, top + plot - v * plot]))
                                  .filter(Boolean);
  chart.append(svg("polyline", { points: coordinates.map((c) => c.join(",")).join(" "), fill: "none",
                                 stroke: "var(--blue)", "stroke-width": 2, "stroke-linejoin": "round" }));
  const last = coordinates[coordinates.length - 1];
  chart.append(svg("circle", { cx: last[0], cy: last[1], r: 3, fill: "var(--blue)" }));
  $("ratio-chart").replaceChildren(chart);
}

// --- start from scratch -----------------------------------------------------

async function flush() {
  const result = $("flush-result");
  const response = await fetch("/admin/cache", {
    method: "DELETE", headers: { Authorization: `Bearer ${$("admin-key").value}` },
  });
  if (response.status === 404) {
    result.textContent = "The admin routes are off. Set SEMCACHE_ADMIN_API_KEY to turn them on.";
    return;
  }
  const body = await response.json();
  result.textContent = response.ok
    ? `Removed ${body.tier1_removed} exact and ${body.tier2_removed ?? 0} semantic entries.`
    : `Refused: ${body.error.code}`;
  refresh();
}

$("compare-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("compare-question").value.trim();
  if (question) compare(question);
});
$("flush").addEventListener("click", flush);

drawLatency();
refresh();
setInterval(refresh, 2000);

// --- this browser's session ---------------------------------------------------

function sessionFigures() {
  const log = readLog();
  const billed = log.reduce((s, r) => s + (r.tokens ? r.tokens.billed : 0), 0);
  const saved = log.reduce((s, r) => s + (r.tokens ? r.tokens.saved : 0), 0);
  const worth = log.reduce((s, r) => s + priceOf(r, "saved"), 0);
  const hits = log.filter((r) => r.status === "exact_hit" || r.status === "semantic_hit");
  const misses = log.filter((r) => r.status === "miss" || r.status === "bypass");
  const avg = (list) => (list.length ? list.reduce((s, r) => s + r.ms, 0) / list.length : 0);
  const secondsSaved = hits.length ? (hits.length * Math.max(0, avg(misses) - avg(hits))) / 1000 : 0;
  return { log, billed, saved, worth, hits: hits.length, secondsSaved,
           share: billed + saved ? saved / (billed + saved) : 0 };
}

function summaryText(f) {
  return [
    "Sem-Cache-Router session",
    `Requests: ${f.log.length} (${f.hits} served from cache)`,
    `Tokens burned: ${number(f.billed)}`,
    `Tokens saved: ${number(f.saved)} (${pct(f.share)} of the total)`,
    `Worth about ${dollars(f.worth)} at gpt-4o-mini rates`,
    `Time saved: about ${f.secondsSaved.toFixed(1)} s`,
  ].join("\n");
}

function drawSession() {
  const f = sessionFigures();
  const card = el("div", "summary");
  if (!f.log.length) {
    card.append(el("div", "sub", "Nothing sent from this browser yet. Ask something on the Chat page, or run the guided demo."));
    $("summary").replaceChildren(card);
    return;
  }
  card.append(el("div", "kicker", "Session"));
  card.append(el("div", "headline", `${number(f.saved)} tokens saved`));
  card.append(el("div", "sub", `${pct(f.share)} of all tokens in this session never reached a provider.`));
  const grid = el("div", "grid4");
  for (const [value, label] of [
    [number(f.log.length), "requests"], [number(f.hits), "from cache"], [number(f.billed), "tokens burned"],
    [dollars(f.worth), "worth, gpt-4o-mini rates"], [`${f.secondsSaved.toFixed(1)} s`, "time saved"],
  ]) {
    const cell = el("div", "cell");
    cell.append(el("b", "num", value), el("span", "", label));
    grid.append(cell);
  }
  card.append(grid);
  $("summary").replaceChildren(card);
}

function csvOf(log) {
  const quote = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const head = ["time", "model", "result", "ms", "estimated", "billed", "saved", "question"];
  const rows = log.map((r) => [new Date(r.time).toISOString(), r.model, r.status, r.ms,
    r.tokens ? r.tokens.estimated : "", r.tokens ? r.tokens.billed : "", r.tokens ? r.tokens.saved : "",
    r.question].map(quote).join(","));
  return [head.join(","), ...rows].join("\n");
}

$("copy-summary").addEventListener("click", () => {
  navigator.clipboard.writeText(summaryText(sessionFigures())).then(() => toast("Copied"), () => toast("Copy was blocked"));
});
$("save-summary").addEventListener("click", () => download("semcache-session.txt", summaryText(sessionFigures())));
$("save-csv").addEventListener("click", () => download("semcache-requests.csv", csvOf(readLog()), "text/csv"));
drawSession();

// --- inside the cache ---------------------------------------------------------

function entryTable(title, rows, columns) {
  const wrap = el("div", "table-wrap");
  wrap.append(el("h3", "", `${title} (${rows.length})`));
  const table = el("table");
  const head = el("tr");
  for (const [label, , right] of columns) head.append(el("th", right ? "r" : "", label));
  const header = el("thead");
  header.append(head);
  const body = el("tbody");
  if (!rows.length) {
    const empty = el("tr", "empty");
    const cell = el("td", "", "Nothing stored.");
    cell.colSpan = columns.length;
    empty.append(cell);
    body.append(empty);
  }
  for (const row of rows) {
    const tr = el("tr");
    for (const [, key, right, get] of columns) {
      tr.append(el("td", `${key === "question" ? "q" : ""}${right ? " num r" : ""}`, String(get(row))));
    }
    body.append(tr);
  }
  table.append(header, body);
  wrap.append(table);
  return wrap;
}

const age = (iso) => {
  const seconds = Math.max(0, Math.round((Date.now() - (typeof iso === "number" ? iso * 1000 : Date.parse(iso))) / 1000));
  return seconds < 90 ? `${seconds}s ago` : seconds < 5400 ? `${Math.round(seconds / 60)}m ago` : `${Math.round(seconds / 3600)}h ago`;
};

async function inspect() {
  const out = $("inspect-result");
  const response = await fetch("/admin/cache/entries?limit=50", { headers: { Authorization: `Bearer ${$("inspect-key").value}` } });
  if (response.status === 404) { out.textContent = "The admin routes are off. Set SEMCACHE_ADMIN_API_KEY to turn them on."; return; }
  const body = await response.json();
  if (!response.ok) { out.textContent = `Refused: ${body.error.code}`; return; }
  out.textContent = body.tier2_state === "ok" ? "" : `The vector index is ${body.tier2_state}, so only the exact tier is shown.`;
  const tables = [entryTable("Exact tier (Redis)", body.tier1, [
    ["Question", "question", false, (r) => r.question], ["Model", "model", false, (r) => r.model],
    ["Tokens", "tokens", true, (r) => number(r.tokens)], ["Hits", "hits", true, (r) => r.hits],
    ["Stored", "created_at", true, (r) => age(r.created_at)],
  ])];
  if (body.tier2) {
    tables.push(entryTable("Meaning tier (Chroma)", body.tier2, [
      ["Question", "question", false, (r) => r.question], ["Answered by", "model", false, (r) => r.model || "-"],
      ["With files", "with_files", false, (r) => (r.with_files ? "yes" : "no")],
      ["Stored", "created_at", true, (r) => age(r.created_at)],
    ]));
  }
  $("inspect-tables").replaceChildren(...tables);
}
$("inspect").addEventListener("click", inspect);
