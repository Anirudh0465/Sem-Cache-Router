// Risks: the look-alike prompts that fool the semantic cache, the token budget, and failover.
import {
  $, addToLog, el, footer, getJSON, mountHeader, number, refreshStatus, send,
} from "/static/js/common.js";

mountHeader("risks");

const WEAK = JSON.parse($("weak-spots-data").textContent);
const MOCK = `${location.protocol}//${location.hostname}:8002`;
let chromaState = null;      // from /health
let threshold = null;        // from /config
let guard = null;

// --- look-alike prompts -----------------------------------------------------

const questionOf = (c, which) => (c.long ? `${WEAK.context} ${c[which]}` : c[which]);
const labelOf = (c, which) => (c.long ? `[handbook] ${c[which]}` : c[which]);

function buildCases() {
  $("cases").replaceChildren(...WEAK.cases.map((c) => {
    const card = el("div", "case");
    card.id = `case-${c.id}`;
    const head = el("h3");
    head.append(el("span", "", c.title), el("span", "score num", `score ${c.score.toFixed(3)}`));
    const qa = el("div", "qa");
    qa.append(el("span", "", c.long ? "Handbook in the prompt, asked first" : "Asked first"), el("b", "", c.a),
              el("span", "", "Then asked"), el("b", "", c.b));
    const run = el("button", "small", "Run this case");
    run.type = "button";
    run.addEventListener("click", () => runCase(c));
    card.append(head, el("p", "why", c.why), qa, run, el("div", "verdict", "Not run yet."));
    return card;
  }));
}

/* What a result means for one case, in words. Returns [style, text, wasWrong]. */
function judge(c, trap) {
  if (trap.status === "semantic_hit") {
    return ["bad", `Wrong answer served. The second prompt was answered with the first one's answer ` +
                   `(similarity ${trap.similarity.toFixed(3)}).`, true];
  }
  if (trap.status === "miss" && trap.check === "rejected") {
    return ["good", "Caught: a similar question was stored, and the check said the answers differ, " +
                    "so the model answered afresh.", false];
  }
  if (trap.status === "miss") {
    if (chromaState !== "ok") {
      const would = threshold !== null && c.score >= threshold;
      return ["off", "The semantic cache is off on this server, so this was a plain miss. " +
        (would ? `On a gateway with it on at threshold ${threshold}, the measured ${c.score.toFixed(3)} ` +
                 "would have served the wrong answer."
               : `Measured ${c.score.toFixed(3)}, below the threshold, so it would be a miss anyway.`), false];
    }
    return ["good", guard && c.id === "negation"
      ? "Blocked by the negation guard: treated as a new prompt, which is correct."
      : "Treated as a new prompt: correct for this pair.", false];
  }
  if (trap.status === "exact_hit") {
    return ["", "Already stored from an earlier run, so it was answered with its own stored answer. " +
                "Empty the cache from the Savings page to run this case again.", false];
  }
  if (trap.status === "throttled") return ["off", `Rate limited. Try again in ${trap.wait} s.`, false];
  return ["", trap.answer, false];
}

/* A request that waits out the rate limiter, since a long prompt reserves a lot of the shared budget. */
async function sendPatiently(question, verdict) {
  let result = await send(question);
  for (let attempt = 0; attempt < 4 && result.status === "throttled"; attempt += 1) {
    verdict.textContent = `Rate limited: waiting ${result.wait} s for the budget to refill...`;
    await new Promise((resolve) => setTimeout(resolve, (Number(result.wait) || 1) * 1000 + 300));
    result = await send(question);
  }
  return result;
}

async function runCase(c) {
  const verdict = $(`case-${c.id}`).querySelector(".verdict");
  verdict.className = "verdict";
  verdict.textContent = "Running...";
  const seed = await sendPatiently(questionOf(c, "a"), verdict);
  addToLog({ ...seed, question: labelOf(c, "a") });
  verdict.textContent = "Running...";
  const trap = await sendPatiently(questionOf(c, "b"), verdict);
  addToLog({ ...trap, question: labelOf(c, "b") });
  const [style, text, wrong] = judge(c, trap);
  verdict.className = `verdict ${style}`;
  verdict.textContent = text;
  return wrong;
}

async function runAll() {
  const button = $("weak-all");
  const out = $("weak-summary");
  button.disabled = true;
  let wrong = 0;
  for (const [index, c] of WEAK.cases.entries()) {
    out.textContent = `Running case ${index + 1} of ${WEAK.cases.length}...`;
    if (await runCase(c)) wrong += 1;
  }
  const traps = WEAK.cases.filter((c) => c.id !== "control").length;
  out.textContent = chromaState === "ok"
    ? `${wrong} of ${traps} look-alike prompts were served a wrong answer.`
    : "The semantic cache is off on this server. Run the gateway locally to see these fail.";
  button.disabled = false;
}

async function loadContext() {
  const dependencies = await refreshStatus();
  chromaState = dependencies ? dependencies.chroma : null;
  try {
    const rows = Object.values(await getJSON("/config")).flat();
    const value = (name) => rows.find((r) => r.setting === name)?.value ?? null;
    threshold = value("similarity_threshold");
    guard = value("semantic_negation_guard");
    $("weak-state").textContent = value("semantic_cache_enabled")
      ? `threshold ${threshold}, negation guard ${guard ? "on" : "off"}`
      : "semantic cache is off on this server";
  } catch (error) {
    $("weak-state").textContent = "complex prompts";
  }
}

// --- the token budget -------------------------------------------------------

/* Fifteen new prompts at once. Random words, so none is a repeat or a rewording of another:
   a cache hit spends no budget and would hide the limit. */
const WORDS = ("apple river engine violin glacier poem harbor tomato satellite ledger cactus orbit lantern " +
               "piano canyon tulip quartz bicycle opera falcon meadow volcano").split(" ");
const fresh = () => `What links ${[...WORDS].sort(() => Math.random() - 0.5).slice(0, 5).join(", ")}?`;

async function burst() {
  const out = $("burst-result");
  const button = $("burst");
  button.disabled = true;
  out.textContent = "Sending 15 prompts...";
  const results = await Promise.all(Array.from({ length: 15 }, () => send(fresh())));
  results.forEach((r) => addToLog(r));
  const limited = results.filter((r) => r.status === "throttled");
  const wait = limited.length ? Math.max(...limited.map((r) => Number(r.wait) || 0)) : 0;
  const lefts = results.filter((r) => r.left !== null).map((r) => Number(r.left)).filter(Number.isFinite);
  const admitted = results.length - limited.length - results.filter((r) => r.status === "error").length;
  out.textContent = limited.length
    ? `${admitted} admitted, ${limited.length} refused with 429. The budget refills in about ${wait} s.`
    : `All ${admitted} admitted: the budget had room for every one.`;
  if (lefts.length) out.textContent += ` Lowest budget seen: ${number(Math.min(...lefts))} tokens.`;
  button.disabled = false;
}

// --- failover (only when the mock provider is running) ---------------------

async function refreshMock() {
  try {
    const stats = await (await fetch(`${MOCK}/stats`)).json();
    $("failover").hidden = false;
    $("vendor-calls").textContent = `Primary ${stats.openai.calls} calls, backup ${stats.anthropic.calls}`;
  } catch (error) {
    $("failover").hidden = true;
  }
}

async function setPrimary(status) {
  await fetch(`${MOCK}/control/openai`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ status }),
  });
  refreshMock();
}

$("weak-all").addEventListener("click", runAll);
$("burst").addEventListener("click", burst);
$("break").addEventListener("click", () => setPrimary(503));
$("fix").addEventListener("click", () => setPrimary(200));

buildCases();
loadContext();
refreshMock();
setInterval(refreshMock, 3000);
footer("Failover shows only when the mock provider is running, as in scripts/demo-ui.sh.");
