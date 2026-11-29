// How it works: the pipeline, and the path your last request took through it.
import { $, mountHeader, readLog, refreshStatus } from "/static/js/common.js";

mountHeader("how");

// Which parts of the pipeline a request reached, and which part answered it.
const PATHS = {
  exact_hit: { reached: ["client", "gateway", "redis"], answeredBy: "redis",
               text: "Redis had the same prompt, so the answer came back without the provider." },
  semantic_hit: { reached: ["client", "gateway", "redis", "chroma"], answeredBy: "chroma",
                  text: "Redis had nothing, but the vector index had a close prompt, so its answer was served." },
  miss: { reached: ["client", "gateway", "redis", "chroma", "provider"], answeredBy: "provider",
          text: "Neither memory matched, so the provider answered and the answer was stored." },
  bypass: { reached: ["client", "gateway", "provider"], answeredBy: "provider",
            text: "The cache was skipped on request, so the provider answered." },
  throttled: { reached: ["client", "gateway"], answeredBy: "gateway",
               text: "The gateway refused the request because the token budget was spent." },
};

function showPath(status) {
  const path = PATHS[status];
  for (const node of $("flow").querySelectorAll(".node")) {
    node.className = "node";
    if (!path) continue;
    const name = node.dataset.node;
    if (name === path.answeredBy) node.classList.add("answered", status);
    else if (path.reached.includes(name)) node.classList.add("passed");
    else node.classList.add("skipped");
  }
  $("path-caption").textContent = path ? path.text : "";
}

const log = readLog().filter((r) => PATHS[r.status]);
if (log.length) {
  const last = log[log.length - 1];
  $("path-note").textContent = `Your last request: ${last.question.slice(0, 50)}`;
  showPath(last.status);
}
refreshStatus();
