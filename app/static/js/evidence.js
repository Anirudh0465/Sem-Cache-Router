// Evidence: the benchmark by model, and the settings the gateway is running with.
import { $, el, getJSON, ms, mountHeader, pair, pct, svg } from "/static/js/common.js";

mountHeader("evidence");

  function benchmarkChart(runs) {
    const series = [
      ["hit_ratio", "Served from cache", "var(--green)"],
      ["cost_saved", "Cost saved", "var(--blue)"],
      ["false_hit_rate", "False hits", "var(--red)"],
    ];
    // Laid out at about the width it is shown at, so its text matches the page.
    const width = 1120, height = 280, left = 44, bottom = 28, top = 12;
    const plot = height - top - bottom;
    const group = (width - left) / runs.length;
    const bar = Math.min(44, (group - 60) / series.length);
    const chart = svg("svg", { class: "chart wide", viewBox: `0 0 ${width} ${height}`, role: "img",
                               "aria-label": "Benchmark results by threshold" });
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      const yy = top + plot - tick * plot;
      chart.append(svg("line", { class: "grid", x1: left, x2: width, y1: yy, y2: yy }));
      chart.append(svg("text", { x: left - 6, y: yy + 3, "text-anchor": "end" }, `${tick * 100}%`));
    }
    runs.forEach((run, index) => {
      const start = left + index * group + (group - bar * series.length) / 2;
      series.forEach(([key, , colour], s) => {
        const value = run[key] ?? 0;
        const h = value * plot;
        chart.append(svg("rect", { x: start + s * bar, y: top + plot - h, width: bar - 3,
                                   height: Math.max(0, h), rx: 2, fill: colour }));
      });
      chart.append(svg("text", { x: left + index * group + group / 2, y: height - 8,
                                 "text-anchor": "middle" }, `threshold ${run.threshold.toFixed(2)}`));
    });
    const legend = el("div", "legend");
    for (const [, label, colour] of series) {
      const item = el("span", "", label);
      const swatch = el("i");
      swatch.style.background = colour;
      item.prepend(swatch);
      legend.append(item);
    }
    return [chart, legend];
  }

  async function loadBenchmark() {
    const box = $("benchmark-body");
    let data;
    try {
      data = await getJSON("/benchmark");
    } catch (error) {
      const panel = el("div", "panel");
      panel.append(el("div", "panel-body faint", "No benchmark results are published on this gateway."));
      box.replaceChildren(panel);
      return;
    }
    const models = data.models;
    const picker = el("div", "picker");
    picker.setAttribute("role", "group");
    picker.setAttribute("aria-label", "Model");
    const detail = el("div", "stack");
    const buttons = models.map((entry, index) => {
      const button = el("button", "", entry.model);
      button.type = "button";
      button.addEventListener("click", () => select(index));
      return button;
    });
    picker.append(...buttons);

    function select(index) {
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
      detail.replaceChildren(...modelPanels(models[index], data));
    }

    const compare = comparePanel(models);
    box.replaceChildren(picker, detail, compare);
    select(0);
  }

  function modelPanels(entry, data) {
    const gateway = entry.runs.filter((run) => run.mode === "gateway");
    const direct = entry.runs.find((run) => run.mode === "direct");

    const chartPanel = el("section", "panel");
    const head = el("div", "panel-head");
    head.append(el("h2", "", "Hit ratio, cost saved and false hits by threshold"));
    head.append(el("span", data.simulated ? "badge-note" : "",
      data.simulated ? "Simulated provider" : `Provider: ${entry.provider}`));
    const body = el("div", "panel-body");
    body.append(...benchmarkChart(gateway));
    body.append(el("p", "note",
      "A lower threshold serves more from cache and saves more, but more of those answers belong " +
      "to a different question. Negated questions (\"open\" against \"not open\") are the hardest case."));
    chartPanel.append(head, body);

    const tablePanel = el("section", "panel");
    const thead = el("div", "panel-head");
    thead.append(el("h2", "", "All runs"), el("span", "num",
      `${direct ? direct.requests : gateway[0]?.requests} requests per run, commit ${entry.commits.join(", ")}`));
    const wrap = el("div", "table-wrap");
    const table = el("table");
    const headRow = el("tr");
    for (const [label, right] of [["Run", false], ["Served from cache", true], ["False hits", true],
                                  ["Negation false hits", true], ["Provider calls", true],
                                  ["Cost saved", true], ["Hit p50", true], ["Miss p50", true]]) {
      headRow.append(el("th", right ? "r" : "", label));
    }
    const header = el("thead");
    header.append(headRow);
    const rows = el("tbody");
    for (const run of entry.runs) {
      const row = el("tr");
      row.append(el("td", "", run.mode === "direct" ? "No cache" : `Threshold ${run.threshold.toFixed(2)}`));
      row.append(el("td", "num r", pct(run.hit_ratio)));
      row.append(el("td", "num r", pct(run.false_hit_rate)));
      row.append(el("td", "num r", pct(run.negation_false_hit_rate)));
      row.append(el("td", "num r", String(run.provider_calls)));
      row.append(el("td", "num r", pct(run.cost_saved)));
      row.append(el("td", "num r", ms(run.hit_p50_ms)));
      row.append(el("td", "num r", ms(run.miss_p50_ms)));
      rows.append(row);
    }
    table.append(header, rows);
    wrap.append(table);
    tablePanel.append(thead, wrap);
    return [chartPanel, tablePanel];
  }

  // The same figures for every model side by side: what the cache decides is the
  // same whichever model answers, so what differs is how long a miss takes.
  function comparePanel(models) {
    const panel = el("section", "panel");
    const head = el("div", "panel-head");
    head.append(el("h2", "", "Models side by side"),
                el("span", "num", "hit ratio / false hits, and miss p50"));
    const wrap = el("div", "table-wrap");
    const table = el("table");
    const runs = models[0].runs;
    const headRow = el("tr");
    headRow.append(el("th", "", "Model"));
    for (const run of runs) {
      headRow.append(el("th", "r", run.mode === "direct" ? "No cache" : `Threshold ${run.threshold.toFixed(2)}`));
    }
    const header = el("thead");
    header.append(headRow);
    const rows = el("tbody");
    for (const entry of models) {
      const row = el("tr");
      row.append(el("td", "", entry.model));
      for (const run of runs) {
        const mine = entry.runs.find((r) => r.label === run.label);
        const text = !mine ? "" : mine.mode === "direct"
          ? `${ms(mine.miss_p50_ms)} miss`
          : `${pct(mine.hit_ratio)} / ${pct(mine.false_hit_rate)}, ${ms(mine.miss_p50_ms)} miss`;
        row.append(el("td", "num r", text));
      }
      rows.append(row);
    }
    table.append(header, rows);
    wrap.append(table);
    const body = el("div", "panel-body");
    body.append(el("p", "note",
      "Only models that returned real answers are shown. A model that returns empty answers, such as a " +
      "reasoning model cut off by a short token limit, cannot be scored for false hits."));
    panel.append(head, wrap, body);
    return panel;
  }

  /* ---------- configuration tab ---------- */

  const GROUPS = { cache: "Cache", limiter: "Rate limiter", providers: "Providers", access: "Access" };

  function shown(value) {
    if (value === true) return "On";
    if (value === false) return "Off";
    if (value === null || value === undefined) return "None";
    return String(value);
  }

  async function loadConfiguration() {
    const box = $("config-body");
    try {
      const groups = await getJSON("/config");
      box.replaceChildren(...Object.entries(groups).map(([group, rows]) => {
        const panel = el("section", "panel");
        const head = el("div", "panel-head");
        head.append(el("h2", "", GROUPS[group] || group));
        const body = el("div", "panel-body");
        const list = el("dl");
        list.append(...rows.map((row) => pair(row.label, shown(row.value))));
        body.append(list);
        panel.append(head, body);
        return panel;
      }));
    } catch (error) {
      const panel = el("div", "panel");
      panel.append(el("div", "panel-body faint", "This gateway does not publish its configuration."));
      box.replaceChildren(panel);
    }
  }

loadBenchmark();
loadConfiguration();
