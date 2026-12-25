"use strict";

const byId = id => document.getElementById(id);
const search = byId("topic-search");
const minimum = byId("minimum");
const list = byId("topics");
const evidence = byId("evidence");
const indicator = byId("connection");
let topics = [];
let selected = null;
let detailKey = "";
let dirty = false;

function node(tag, text, style = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = style;
  return el;
}

function localTime(micros) {
  return new Date(micros / 1000).toLocaleString();
}

async function request(path, options = {}) {
  const response = await fetch(path, { signal: AbortSignal.timeout(5000), ...options });
  if (!response.ok) throw new Error("Request failed");
  return response.json();
}

async function showEntries(topic) {
  const key = topic ? [topic.id, topic.count, topic.pending, topic.title].join("/") : "";
  if (detailKey === key) return;
  detailKey = key;
  evidence.replaceChildren();
  if (!topic) return;
  evidence.append(node("h3", topic.title || "Processing topic"),
    node("p", "Latest entries · up to 100", "memory-meta"));
  try {
    const { entries } = await request("/api/topics/" + topic.id);
    if (detailKey !== key) return;
    for (const entry of entries) {
      const item = node("article", "");
      const score = entry.score == null ? "First topic" : entry.score.toFixed(4);
      item.append(node("time", localTime(entry.timestamp), "memory-meta"),
        node("p", entry.source), node("pre", entry.message),
        node("p", `Similarity ${score} · Threshold ${entry.threshold}`, "memory-meta"));
      evidence.append(item);
    }
  } catch {
    if (detailKey === key) {
      evidence.append(node("p", "Unable to load entries."));
      detailKey = "";
    }
  }
}

function render() {
  const query = search.value.trim().toLowerCase();
  const rows = topics.filter(t => (t.title + " " + t.summary).toLowerCase().includes(query));
  const active = rows.find(t => t.id === selected) || rows[0];
  selected = active?.id;
  byId("topic-count").textContent = rows.length;
  list.replaceChildren();
  for (const topic of rows) {
    const row = node("button", "", "topic-row");
    row.setAttribute("aria-pressed", String(topic.id === selected));
    row.append(node("strong", topic.title || `Topic #${topic.id}`),
      node("span", `${localTime(topic.updated)} · ${topic.count} entries${topic.pending ? " · Summary pending" : ""}`, "memory-meta"),
      node("span", topic.summary, "memory-summary"));
    row.onclick = () => {
      selected = topic.id;
      list.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      row.setAttribute("aria-pressed", "true");
      showEntries(topic);
      if (matchMedia("(max-width: 760px)").matches) evidence.scrollIntoView();
    };
    list.append(row);
  }
  if (!rows.length) list.append(node("p", query ? "No matching topics." : "Waiting for journal entries…", "empty-state"));
  showEntries(active);
}

search.oninput = render;
minimum.oninput = () => { dirty = true; };
byId("threshold").onsubmit = async event => {
  event.preventDefault();
  const score = minimum.valueAsNumber;
  try {
    await request("/api/recall/settings", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({min_score: score}),
    });
    dirty = minimum.valueAsNumber !== score;
    byId("feedback").textContent = "Saved";
  } catch {
    byId("feedback").textContent = "Unable to save settings.";
  }
};

async function poll() {
  try {
    const state = await request("/api/topics");
    byId("model").textContent = displayModelName(state.model);
    byId("embedding-model").textContent = displayModelName(state.embedding_model);
    renderHostMetrics(state.host_metrics);
    if (!dirty && document.activeElement !== minimum) minimum.value = state.min_score;
    byId("last-scan").textContent = state.checked
      ? new Date(state.checked * 1000).toLocaleString() : "Waiting for collector";
    indicator.dataset.state = state.error ? "error" : state.pending || !state.checked ? "busy" : "ready";
    indicator.querySelector("span").textContent = state.error || (state.pending ? `${state.pending} pending` : state.checked ? "Ready" : "Waiting");
    if (JSON.stringify(topics) !== JSON.stringify(state.topics) || !list.childElementCount) {
      topics = state.topics;
      render();
    }
  } catch {
    indicator.dataset.state = "error";
    indicator.querySelector("span").textContent = "Disconnected";
  } finally {
    setTimeout(poll, 3000);
  }
}
poll();
