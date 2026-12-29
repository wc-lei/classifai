"""Built-in HTML search UI for the ClassifAI FastAPI server."""

from __future__ import annotations

import html
import json


def render_search_ui(endpoint_names: list[str], max_query_length: int) -> str:
    """Render the simple HTML search UI for the supplied endpoint names.

    Args:
        endpoint_names (list[str]): Names of the registered vector store endpoints.
        max_query_length (int): Maximum permitted query text length.

    Returns:
        str: Complete HTML document.
    """
    options = "\n".join(
        f'<option value="{html.escape(name, quote=True)}">{html.escape(name)}</option>' for name in endpoint_names
    )
    endpoints_json = json.dumps(endpoint_names).replace("</", "<\\/")
    return (
        _UI_TEMPLATE.replace("__ENDPOINT_OPTIONS__", options)
        .replace("__ENDPOINTS_JSON__", endpoints_json)
        .replace("__MAX_QUERY_LENGTH__", str(max_query_length))
    )


_UI_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISCO-08 Occupation Search</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; line-height: 1.5; }
  main { max-width: 860px; margin: 0 auto; padding: 2rem 1rem 3rem; }
  h1 { margin-bottom: 0.25rem; }
  .muted { color: #6b7280; font-size: 0.9rem; }
  .attribution { font-size: 0.78rem; margin-top: 0; }
  .qdrant-credit a { display: inline-flex; align-items: center; gap: 0.35rem; color: inherit; }
  .qdrant-mark { height: 1rem; width: auto; vertical-align: middle; }
  form { display: grid; gap: 0.75rem; margin: 1.5rem 0; }
  label { font-weight: 600; }
  select, textarea, button { font: inherit; padding: 0.6rem; border-radius: 0.4rem; }
  textarea { width: 100%; box-sizing: border-box; resize: vertical; }
  button { justify-self: start; cursor: pointer; padding-inline: 1.5rem; }
  button:disabled { cursor: wait; opacity: 0.6; }
  #counter { font-size: 0.85rem; color: #6b7280; }
  #status { min-height: 1.5rem; margin: 1rem 0; font-weight: 600; }
  .result { border: 1px solid #d1d5db; border-radius: 0.5rem; padding: 1rem; margin-bottom: 1rem; }
  .result-header { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: baseline; margin-bottom: 0.5rem; }
  .rank { font-weight: 700; }
  .label { font-family: monospace; font-size: 0.95rem; }
  .score { color: #6b7280; font-size: 0.9rem; }
  .title { margin: 0.25rem 0; font-size: 1.1rem; }
  .meta { margin: 0.25rem 0 0.75rem; color: #6b7280; font-size: 0.85rem; }
  pre.text { white-space: pre-wrap; word-break: break-word; margin: 0; padding: 0.75rem; background: rgba(127, 127, 127, 0.08); border-radius: 0.35rem; }
</style>
</head>
<body>
<main>
  <h1>ISCO-08 Occupation Search</h1>
  <p class="muted attribution">
    Based on the original ClassifAI project by the ONS Data Science Campus:
    <a href="https://github.com/datasciencecampus/classifai" target="_blank" rel="noopener noreferrer">github.com/datasciencecampus/classifai</a>
  </p>
  <p class="muted attribution qdrant-credit">
    <a href="https://qdrant.tech/" target="_blank" rel="noopener noreferrer">
      <img class="qdrant-mark" src="https://qdrant.tech/brand-kit/brand-assets/logo/qdrant-brandmark-primary.svg" alt="">
      <span>powered by Qdrant</span>
    </a>
  </p>
  <p class="muted">Enter occupation keywords or a short job description to find matching occupations.</p>
  <form id="search-form">
    <label for="endpoint">Collection endpoint</label>
    <select id="endpoint" name="endpoint">__ENDPOINT_OPTIONS__</select>
    <label for="query">Search text</label>
    <textarea id="query" name="query" rows="5" required maxlength="__MAX_QUERY_LENGTH__" placeholder="e.g. woodworking machine operator"></textarea>
    <div id="counter" aria-live="polite"></div>
    <button type="submit" id="search-button">Search</button>
  </form>
  <section id="status" aria-live="polite"></section>
  <section id="results"></section>
  <p class="muted"><a href="/docs">API documentation</a></p>
</main>
<script>
const ENDPOINTS = __ENDPOINTS_JSON__;
const MAX_QUERY_LENGTH = __MAX_QUERY_LENGTH__;
const N_RESULTS = 5;

const form = document.getElementById("search-form");
const endpointSelect = document.getElementById("endpoint");
const queryInput = document.getElementById("query");
const counter = document.getElementById("counter");
const button = document.getElementById("search-button");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");

function updateCounter() {
  counter.textContent = queryInput.value.length + " / " + MAX_QUERY_LENGTH + " characters";
}
queryInput.addEventListener("input", updateCounter);
updateCounter();

function clearElement(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function makeElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

form.addEventListener("submit", async function (event) {
  event.preventDefault();
  const text = queryInput.value.trim();
  const endpoint = endpointSelect.value;
  clearElement(resultsEl);
  if (!text) {
    statusEl.textContent = "Enter a search query first.";
    return;
  }
  if (text.length > MAX_QUERY_LENGTH) {
    statusEl.textContent = "Query must be " + MAX_QUERY_LENGTH + " characters or fewer.";
    return;
  }
  if (!ENDPOINTS.includes(endpoint)) {
    statusEl.textContent = "Unknown endpoint.";
    return;
  }

  button.disabled = true;
  statusEl.textContent = "Searching...";
  try {
    const response = await fetch("/" + encodeURIComponent(endpoint) + "/search?n_results=" + N_RESULTS, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entries: [{ id: String(Date.now()), query: text }] }),
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (ignored) {
      payload = null;
    }
    if (!response.ok) {
      let detail = "Request failed (" + response.status + ")";
      if (payload && payload.detail) {
        detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      }
      throw new Error(detail);
    }
    const sets = (payload && payload.data) || [];
    const entries = [];
    for (const set of sets) {
      for (const entry of (set.entries || [])) {
        entries.push(entry);
      }
    }
    if (!entries.length) {
      statusEl.textContent = "No results found.";
      return;
    }
    statusEl.textContent = "Found " + entries.length + " result(s).";
    for (const entry of entries) {
      const card = makeElement("article", "result");
      const header = makeElement("div", "result-header");
      header.appendChild(makeElement("span", "rank", "#" + entry.rank));
      header.appendChild(makeElement("span", "label", entry.doc_label));
      const scoreText = typeof entry.score === "number" ? entry.score.toFixed(4) : entry.score;
      header.appendChild(makeElement("span", "score", "score " + scoreText));
      card.appendChild(header);
      if (entry.title) {
        card.appendChild(makeElement("h2", "title", entry.title));
      }
      const metaParts = [];
      if (entry.__id__ !== undefined && entry.__id__ !== null) {
        metaParts.push("ID: " + entry.__id__);
      }
      if (entry.level !== undefined && entry.level !== null) {
        metaParts.push("Level: " + entry.level);
      }
      if (metaParts.length) {
        card.appendChild(makeElement("p", "meta", metaParts.join(" | ")));
      }
      card.appendChild(makeElement("pre", "text", entry.doc_text || ""));
      resultsEl.appendChild(card);
    }
  } catch (error) {
    statusEl.textContent = error.message || "Search failed.";
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>
"""
