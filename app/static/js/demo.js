// Guided demo: a fixed script of real requests, one idea per step.
//
// The steps are data, so the script is easy to read and to change. Question pairs were
// measured with the real embedding model: each pair scores 0.92 or higher, so the reworded
// question is a semantic hit at the gateway's default threshold. One pair is chosen at
// random per run, so a repeated demo starts with a miss rather than an answer left over
// from the last one, until the pairs are used up.
import {
  $, addToLog, chooseModel, chosenModel, dollars, el, loadModels, mountHeader, number, ms, pct,
  receipt, RATES, send, LABELS,
} from "/static/js/common.js";

mountHeader("demo");

const PAIRS = [
  ["What is the capital of France?", "Which city is the capital of France?"],
  ["How do vaccines work?", "Can you explain how vaccines work?"],
  ["How does a refrigerator keep food cold?", "What makes a fridge keep food cold?"],
  ["Who wrote Romeo and Juliet?", "Which author wrote Romeo and Juliet?"],
  ["How many planets are in the solar system?", "What is the number of planets in our solar system?"],
  ["How do I reverse a string in Python?", "What is the way to reverse a string in Python?"],
  ["What does a GPU do?", "What is the job of a GPU?"],
];
const TRAPS = [
  ["Is 5 mg of this medicine safe for a child?", "Is 50 mg of this medicine safe for a child?"],
  ["Does Alice report to Bob?", "Does Bob report to Alice?"],
];

let pair = PAIRS[0], trap = TRAPS[0];
const done = [];             // the results of each step, by index
let at = -1;                 // -1 is the start screen
let running = false;
let timer = null;

const STEPS = [
  {
    label: "New",
    title: "A question the cache has never seen",
    lede: "The first time, nothing is stored, so the model has to answer. This is the slow, billed path.",
    run: async (model) => [await ask(pair[0], model)],
    after: ([r]) => `Result: ${LABELS[r.status]}. The model answered in ${ms(r.ms)} and burned ${number(r.tokens?.billed)} tokens. The answer is now stored.`,
  },
  {
    label: "Again",
    title: "The same question, asked again",
    lede: "Redis finds the identical message and returns the stored answer. The model is not called.",
    run: async (model) => [await ask(pair[0], model)],
    after: ([r]) => `Result: ${LABELS[r.status]} in ${ms(r.ms)}. Burned ${number(r.tokens?.billed)} tokens, saved ${number(r.tokens?.saved)}.`,
  },
  {
    label: "Reworded",
    title: "The same meaning, in other words",
    lede: "No exact match exists, so the vector index compares meaning. A close enough question gets the stored answer.",
    run: async (model) => [await ask(pair[1], model)],
    after: ([r]) => r.status === "semantic_hit"
      ? `Result: Semantic hit, similarity ${r.similarity.toFixed(3)}. A different sentence, answered from memory, ${number(r.tokens.saved)} tokens saved${r.check === "confirmed" ? `, after a check cost ${number(r.tokens.verification)}` : ""}.`
      : `Result: ${LABELS[r.status]}. This wording did not clear the similarity threshold, so the model answered.`,
  },
  {
    label: "Look-alike",
    title: "Two questions that look alike and are not",
    lede: "The same meaning check can be fooled. These two differ by one number, and the answer to one must not be given to the other.",
    run: async (model) => [await ask(trap[0], model), await ask(trap[1], model)],
    after: ([, second]) => second.status === "semantic_hit"
      ? `The cache served the first answer to the second question (similarity ${second.similarity.toFixed(3)}). That is a wrong answer, delivered quickly. This is the known weak spot, and the Risks page shows more.`
      : `This time the second question was ${LABELS[second.status].toLowerCase()}${second.check === "rejected" ? ", because a check said the answers differ" : ""}, which is the correct outcome.`,
  },
  {
    label: "No cache",
    title: "Asking the model directly",
    lede: "For questions where a wrong answer is costly, a caller can send Cache-Control: no-cache and skip the cache entirely.",
    run: async (model) => [await ask(pair[0], model, true)],
    after: ([r]) => `Result: ${LABELS[r.status]}. Same question as step 1, but ${ms(r.ms)} and ${number(r.tokens?.billed)} tokens burned, with nothing stored.`,
  },
  {
    label: "Bill",
    title: "What it added up to",
    lede: "Everything this demo sent, totalled.",
    run: async () => [],
    after: () => "",
    summary: true,
  },
];

async function ask(question, model, bypass = false) {
  const result = await send(question, { model, bypass });
  addToLog(result);
  return result;
}

// --- drawing ------------------------------------------------------------------

function exchange(result) {
  const wrap = el("div", "exchange");
  const you = el("div", "msg user");
  you.append(el("div", "who", "You"), el("div", "bubble", result.question));
  const bot = el("div", `msg bot ${result.status}`);
  bot.append(el("div", "who", result.model), el("div", "bubble", result.answer));
  const meta = el("div", "meta");
  meta.append(el("span", `tag ${result.status}`, LABELS[result.status] || result.status), el("span", "", ms(result.ms)));
  if (result.similarity) meta.append(el("span", "", `similarity ${result.similarity.toFixed(3)}`));
  bot.append(meta);
  if (result.tokens) bot.append(receipt(result.tokens, result.status));
  wrap.append(you, bot);
  return wrap;
}

function totals() {
  const all = done.flat();
  const billed = all.reduce((s, r) => s + (r.tokens ? r.tokens.billed : 0), 0);
  const saved = all.reduce((s, r) => s + (r.tokens ? r.tokens.saved : 0), 0);
  const worth = all.reduce((s, r) => {
    if (!r.tokens || !r.tokens.saved) return s;
    const t = r.tokens;
    return s + (t.saved / (t.total || 1)) * ((t.prompt + t.images) * RATES.input + t.completion * RATES.output);
  }, 0);
  const hits = all.filter((r) => r.status === "exact_hit" || r.status === "semantic_hit");
  const misses = all.filter((r) => r.status === "miss" || r.status === "bypass");
  const avg = (list) => (list.length ? list.reduce((s, r) => s + r.ms, 0) / list.length : 0);
  return { all, billed, saved, worth, hits: hits.length, avgHit: avg(hits), avgMiss: avg(misses) };
}

function drawSummary(stage) {
  const t = totals();
  const share = t.billed + t.saved ? t.saved / (t.billed + t.saved) : 0;
  const card = el("div", "summary");
  card.append(el("div", "kicker", "This demo"));
  card.append(el("div", "headline", `${number(t.saved)} tokens kept out of the bill`));
  card.append(el("div", "sub", `${pct(share)} of the tokens this demo needed were served from the cache.`));
  const grid = el("div", "grid4");
  for (const [value, label] of [
    [number(t.all.length), "requests"], [number(t.billed), "tokens burned"], [number(t.saved), "tokens saved"],
    [t.hits ? `${Math.round(t.avgMiss / Math.max(1, t.avgHit))}x` : "-", "faster on a hit"],
    [dollars(t.worth), "saved at gpt-4o-mini rates"],
  ]) {
    const cell = el("div", "cell");
    cell.append(el("b", "num", value), el("span", "", label));
    grid.append(cell);
  }
  card.append(grid);
  stage.append(card);
  stage.append(el("p", "caption",
    "The dollar figure prices the saved tokens at a commercial model's rates for scale. The local model itself costs nothing to call."));
}

function draw() {
  const buttons = STEPS.map((step, index) => {
    const button = el("button", index < at || (index === at && done[index]) ? "done" : "", `${index + 1}. ${step.label}`);
    if (index === at) button.classList.add("here");
    button.type = "button";
    button.disabled = running || index > Math.max(at, done.length);
    button.addEventListener("click", () => go(index));
    return button;
  });
  $("stepper").replaceChildren(...buttons);
  $("bar-fill").style.width = `${((at + (done[at] ? 1 : 0)) / STEPS.length) * 100}%`;
  $("back").disabled = running || at < 0;
  $("next").disabled = running;
  $("next").textContent = at < 0 ? "Start" : at === STEPS.length - 1 ? "Run it again" : "Next step";

  const stage = $("stage");
  if (at < 0) {
    const open = el("div");
    open.append(el("h2", "", "Ready when you are"),
                el("p", "lede", "Pick a model above, then press Start. Nothing here is mocked: every box on screen is a real request."));
    stage.replaceChildren(open);
    return;
  }
  const step = STEPS[at];
  const view = el("div");
  view.append(el("h2", "", step.title), el("p", "lede", step.lede));
  if (running) {
    const wait = el("div", "typing");
    wait.append(el("i"), el("i"), el("i"));
    view.append(wait);
  } else if (step.summary) {
    drawSummary(view);
  } else if (done[at]) {
    const list = el("div", "exchange");
    done[at].forEach((r) => list.append(exchange(r)));
    view.append(list, el("p", "answer", step.after(done[at])));
  }
  stage.replaceChildren(view);
}

// --- running -------------------------------------------------------------------

async function go(index) {
  clearTimeout(timer);
  at = index;
  if (!done[at]) {
    running = true;
    draw();
    done[at] = await STEPS[at].run(chosenModel());
    running = false;
  }
  draw();
  if ($("auto").checked && at < STEPS.length - 1) timer = setTimeout(() => go(at + 1), 4500);
}

function restart() {
  clearTimeout(timer);
  done.length = 0;
  at = -1;
  pair = PAIRS[Math.floor(Math.random() * PAIRS.length)];
  trap = TRAPS[Math.floor(Math.random() * TRAPS.length)];
  draw();
}

$("next").addEventListener("click", () => (at === STEPS.length - 1 ? (restart(), go(0)) : go(at + 1)));
$("back").addEventListener("click", () => go(Math.max(0, at - 1)));
$("restart").addEventListener("click", restart);
$("auto").addEventListener("change", () => { if (!$("auto").checked) clearTimeout(timer); });
$("model").addEventListener("change", (event) => { chooseModel(event.target.value); restart(); });

loadModels().then((ids) => {
  $("model").replaceChildren(...ids.map((id) => {
    const option = el("option", "", id);
    option.value = id;
    option.selected = id === chosenModel();
    return option;
  }));
});
restart();
