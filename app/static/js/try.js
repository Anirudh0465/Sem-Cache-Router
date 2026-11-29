// Try it: send a prompt, with files if wanted, and show what it cost and what was saved.
import {
  $, LABELS, addToLog, clearLog, dollars, el, footer, mountHeader, number, ms, pair, priceOf,
  readLog, send, upload,
} from "/static/js/common.js";

mountHeader("try");

const MAX_FILES = 5;
const files = [];            // {state: "busy" | "ok" | "failed", name, data, message}
let busy = false;

// --- attachments ------------------------------------------------------------

function describe(file) {
  if (file.kind === "pdf") {
    const note = file.note ? ` ${file.note}` : "";
    return `PDF, ${file.pages} ${file.pages === 1 ? "page" : "pages"}, ${number(file.tokens)} tokens.${note}`;
  }
  return `Image ${file.width} by ${file.height}, about ${number(file.tokens)} tokens (an estimate).`;
}

function renderFiles() {
  $("files").replaceChildren(...files.map((entry, index) => {
    const row = el("div", `file${entry.state === "failed" ? " failed" : ""}`);
    row.append(el("span", "name", entry.name));
    const meta = entry.state === "busy" ? "Reading..." : entry.state === "failed"
      ? entry.message : describe(entry.data);
    row.append(el("span", "meta", meta));
    const remove = el("button", "small", "Remove");
    remove.type = "button";
    remove.addEventListener("click", () => { files.splice(index, 1); renderFiles(); });
    row.append(remove);
    return row;
  }));
}

async function addFiles(list) {
  for (const file of list) {
    if (files.filter((f) => f.state !== "failed").length >= MAX_FILES) {
      files.push({ state: "failed", name: file.name, message: `At most ${MAX_FILES} files per prompt.` });
      continue;
    }
    const entry = { state: "busy", name: file.name };
    files.push(entry);
    renderFiles();
    const outcome = await upload(file);
    if (outcome.ok) Object.assign(entry, { state: "ok", data: outcome.file });
    else Object.assign(entry, { state: "failed", message: outcome.message });
    renderFiles();
  }
}

$("attach").addEventListener("click", () => $("picker").click());
$("picker").addEventListener("change", (event) => { addFiles([...event.target.files]); event.target.value = ""; });
const drop = $("drop");
for (const name of ["dragenter", "dragover"]) {
  drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
}
for (const name of ["dragleave", "drop"]) {
  drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.remove("over"); });
}
drop.addEventListener("drop", (event) => addFiles([...event.dataTransfer.files]));

// --- the answer and its tokens ----------------------------------------------

const WHERE = {
  exact_hit: () => "Answered from Redis by exact match. The provider was not called.",
  semantic_hit: (r) => `Answered from the vector index: the stored answer to a similar prompt ` +
                       `(similarity ${r.similarity.toFixed(3)}). The provider was not called.`,
  miss: () => "Nothing stored matched, so the provider answered, and the answer is now stored.",
  bypass: () => "You asked to skip the cache, so the provider answered and nothing was stored.",
};

function tokenCard(result) {
  const t = result.tokens;
  const card = el("div", "tokens");
  card.append(el("h3", "", "Tokens for this prompt"));
  const list = el("dl");
  const hasPdf = t.files.some((f) => f.kind === "pdf");
  list.append(pair(hasPdf ? "Your prompt and the PDF text" : "Your prompt", number(t.prompt)));
  if (t.images) list.append(pair("Images (estimated)", number(t.images)));
  list.append(pair("The reply", number(t.completion)));
  const total = pair("Total", number(t.total));
  total.classList.add("total");
  list.append(total);
  card.append(list);

  const tiles = el("div", "pair");
  const billed = el("div", "tile billed");
  billed.append(el("div", "big num", number(t.billed)), el("div", "label", "Billed to the provider"));
  const saved = el("div", "tile saved");
  saved.append(el("div", "big num", number(t.saved)), el("div", "label", "Saved by the cache"));
  tiles.append(billed, saved);
  card.append(tiles);

  if (result.status === "semantic_hit") {
    card.append(el("p", "caption",
      "For a reworded prompt, saved is what the stored answer cost, which stands in for a fresh one."));
  }
  if (t.files.length) {
    const used = el("p", "caption");
    used.textContent = "Files: " + t.files.map((f) =>
      `${f.name} (${number(f.tokens)} tokens${f.estimated ? ", estimated" : ""})`).join("; ");
    card.append(used);
  }
  return card;
}

function showResult(result) {
  const body = $("result-body");
  const head = el("div", "row");
  head.append(el("span", `tag ${result.status}`, LABELS[result.status] || result.status),
              el("span", "muted num", ms(result.ms)));
  body.replaceChildren(head);
  if (!result.tokens) {
    body.append(el("p", "answer", result.answer));
    $("result").hidden = false;
    return;
  }
  body.append(el("p", "answer", result.answer));
  const where = WHERE[result.status];
  if (where) body.append(el("p", "caption", where(result)));
  body.append(tokenCard(result));
  $("result").hidden = false;
}

// --- this session -----------------------------------------------------------

function renderSession() {
  const log = readLog();
  const billed = log.reduce((sum, r) => sum + (r.tokens ? r.tokens.billed : 0), 0);
  const saved = log.reduce((sum, r) => sum + (r.tokens ? r.tokens.saved : 0), 0);
  const worth = log.reduce((sum, r) => sum + priceOf(r, "saved"), 0);
  const totals = $("totals");
  if (!log.length) {
    totals.replaceChildren(el("span", "faint", "Nothing asked yet."));
  } else {
    const list = el("dl");
    list.append(pair("Requests", number(log.length)), pair("Billed to the provider", `${number(billed)} tokens`),
                pair("Saved by the cache", `${number(saved)} tokens`),
                pair("Worth about", `${dollars(worth)} at gpt-4o-mini rates`));
    totals.replaceChildren(list);
  }
  const rows = log.slice(-8).reverse().map((r) => {
    const row = el("tr");
    row.append(el("td", "q", r.question));
    const cell = el("td");
    cell.append(el("span", `tag ${r.status}`, LABELS[r.status] || r.status));
    row.append(cell, el("td", "num r", r.tokens ? number(r.tokens.billed) : "-"),
               el("td", "num r", r.tokens ? number(r.tokens.saved) : "-"));
    return row;
  });
  $("session").replaceChildren(...rows);
}

// --- sending ----------------------------------------------------------------

async function submit(event) {
  event.preventDefault();
  const question = $("prompt").value.trim();
  if (!question || busy) return;
  if (files.some((f) => f.state === "busy")) return;
  busy = true;
  $("send").disabled = true;
  $("send").textContent = "Sending...";
  const ids = files.filter((f) => f.state === "ok").map((f) => f.data.id);
  const result = await send(question, { bypass: $("skip").checked, attachments: ids });
  addToLog(result);
  showResult(result);
  renderSession();
  busy = false;
  $("send").disabled = false;
  $("send").textContent = "Send";
}

$("ask-form").addEventListener("submit", submit);
$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("ask-form").requestSubmit();
});
$("clear").addEventListener("click", () => { clearLog(); renderSession(); });

renderSession();
footer("Answers come from whichever provider the gateway is configured with. Press Ctrl+Enter to send.");
