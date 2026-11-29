// Shared by every page of the console. Plain JavaScript, no framework and no build step.
//
// Everything that comes back from the gateway is written with textContent, never as
// markup, so an answer from a model can never inject anything into a page. Charts are
// SVG built element by element for the same reason. Nothing is loaded from outside.

export const $ = (id) => document.getElementById(id);

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const SVG = "http://www.w3.org/2000/svg";
export function svg(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

export function pair(label, value, valueClass = "num") {
  const row = el("div", "kv");
  row.append(el("dt", "", label), el("dd", valueClass, value));
  return row;
}

export const number = (n) => (n === null || n === undefined ? "-" : Number(n).toLocaleString());
export const pct = (v) => (v === null || v === undefined ? "-" : `${Math.round(v * 100)}%`);
export const ms = (v) => (v === null || v === undefined ? "-" : `${Math.round(v)} ms`);

// The gateway's own gpt-4o-mini rates, used to price tokens that no provider billed.
export const RATES = { input: 0.15 / 1e6, output: 0.6 / 1e6 };
export const dollars = (usd) => `$${usd < 0.01 ? usd.toFixed(5) : usd.toFixed(3)}`;

export const LABELS = {
  exact_hit: "Exact hit", semantic_hit: "Semantic hit", miss: "Miss",
  bypass: "Provider directly", throttled: "Rate limited", error: "Error",
};
export const COLOURS = {
  exact_hit: "var(--green)", semantic_hit: "var(--blue)", miss: "var(--red)",
  bypass: "var(--violet)", throttled: "var(--amber)", error: "var(--faint)",
};

// --- talking to the gateway -------------------------------------------------

const KEY = { Authorization: "Bearer demo" };

export async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}

/* One chat request, described: where the answer came from or why there was none.
   A 429 carries the wait in its Retry-After header. */
export async function send(question, { bypass = false, attachments = [] } = {}) {
  const started = performance.now();
  const result = { question, status: "error", answer: "", similarity: null, tokens: null,
                   left: null, wait: null, ms: 0, files: attachments.length };
  const headers = { "Content-Type": "application/json", ...KEY };
  if (bypass) headers["Cache-Control"] = "no-cache";
  const request = { model: "gpt-4o-mini", messages: [{ role: "user", content: question }] };
  if (attachments.length) request.attachments = attachments;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST", headers, body: JSON.stringify(request),
    });
    const body = await response.json();
    result.left = response.headers.get("x-ratelimit-remaining-tokens");
    if (response.ok) {
      result.status = body.semcache_status;
      result.answer = body.choices[0].message.content;
      result.similarity = body.semcache_similarity;
      result.tokens = body.semcache_tokens;
    } else if (response.status === 429) {
      result.status = "throttled";
      result.wait = response.headers.get("retry-after");
      result.answer = `Over the token budget. Try again in ${result.wait} s.`;
    } else {
      result.answer = body.error ? body.error.message : `HTTP ${response.status}`;
    }
  } catch (error) {
    result.answer = "No response from the gateway.";
  }
  result.ms = Math.round(performance.now() - started);
  return result;
}

/* Upload one file. Resolves to {ok: true, file} or {ok: false, message}. */
export async function upload(file) {
  try {
    const response = await fetch("/v1/attachments", {
      method: "POST",
      headers: { ...KEY, "X-Filename": encodeURIComponent(file.name),
                 "Content-Type": "application/octet-stream" },
      body: file,
    });
    const body = await response.json();
    if (!response.ok) return { ok: false, message: body.error ? body.error.message : `HTTP ${response.status}` };
    return { ok: true, file: body };
  } catch (error) {
    return { ok: false, message: "The upload did not reach the gateway." };
  }
}

// --- this browser session's requests ----------------------------------------

const STORE = "semcache.session";

export function readLog() {
  try {
    return JSON.parse(sessionStorage.getItem(STORE) || "[]");
  } catch (error) {
    return [];
  }
}

export function addToLog(result) {
  const record = {
    time: Date.now(), question: result.question.slice(0, 160), status: result.status, ms: result.ms,
    similarity: result.similarity, files: result.files,
    tokens: result.tokens ? {
      prompt: result.tokens.prompt, completion: result.tokens.completion, images: result.tokens.images,
      total: result.tokens.total, billed: result.tokens.billed, saved: result.tokens.saved,
    } : null,
  };
  try {
    sessionStorage.setItem(STORE, JSON.stringify([...readLog(), record].slice(-60)));
  } catch (error) { /* storage can be blocked; the page works without it */ }
  return record;
}

export function clearLog() {
  try { sessionStorage.removeItem(STORE); } catch (error) { /* ignored */ }
}

/* What a record's tokens would have cost at the gateway's rates: the saved ones, or the billed ones. */
export function priceOf(record, which) {
  if (!record.tokens || !record.tokens[which]) return 0;
  const t = record.tokens;
  const share = t[which] / (t.total || 1);
  return share * ((t.prompt + t.images) * RATES.input + t.completion * RATES.output);
}

// --- the header every page shares ------------------------------------------

const PAGES = [
  ["/", "Try it", "try"], ["/savings", "Savings", "savings"], ["/how-it-works", "How it works", "how"],
  ["/risks", "Risks", "risks"], ["/evidence", "Evidence", "evidence"],
];

export function mountHeader(active) {
  const bar = $("bar");
  const inner = el("div", "bar-inner");
  const brand = el("a", "brand", "Sem-Cache-Router");
  brand.href = "/";
  const tabs = el("nav", "tabs");
  tabs.setAttribute("aria-label", "Pages");
  for (const [href, label, id] of PAGES) {
    const link = el("a", "", label);
    link.href = href;
    if (id === active) link.setAttribute("aria-current", "page");
    tabs.append(link);
  }
  const status = el("div", "status");
  status.append(el("span", "chip", "Redis"), el("span", "chip", "Chroma"));
  status.children[0].id = "chip-redis";
  status.children[1].id = "chip-chroma";
  inner.append(brand, tabs, status);
  bar.append(inner);
  refreshStatus();
  setInterval(refreshStatus, 5000);
}

export async function refreshStatus() {
  try {
    const health = await getJSON("/health");
    for (const name of ["redis", "chroma"]) {
      const state = health.dependencies[name];
      const chip = $(`chip-${name}`);
      chip.className = `chip ${state}`;
      chip.textContent = `${name === "redis" ? "Redis" : "Chroma"} ${state}`;
    }
    return health.dependencies;
  } catch (error) {
    const chip = $("chip-redis");
    chip.className = "chip unreachable";
    chip.textContent = "Gateway unreachable";
    return null;
  }
}

export function footer(text) {
  const node = $("footer");
  if (node) node.textContent = text;
}
