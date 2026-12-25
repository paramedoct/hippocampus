"use strict";

const byId = id => document.getElementById(id);
const search = byId("memory-search");
const minimum = byId("minimum");
const list = byId("topics");
const evidence = byId("evidence");
const panel = byId("topic-detail");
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
  if (memoryOrder.getAttribute("aria-pressed") === "true") rows.reverse();
  const active = rows.find(t => t.id === selected) || rows[0];
  selected = active?.id;

  list.replaceChildren();
  const days = new Map();
  for (const topic of rows) {
    const date = new Date(topic.updated / 1000);
    const day = memoryDate.format(date);
    if (!days.has(day)) {
      const section = node("section", "", "memory-day");
      section.append(node("h3", day));
      days.set(day, section);
      list.append(section);
    }
    const row = node("button", "", "memory-record topic-row");
    row.classList.toggle("selected", topic.id === selected);
    row.setAttribute("aria-pressed", String(topic.id === selected));
    const body = node("span", "");
    body.append(node("strong", topic.title || `Topic #${topic.id}`),
      node("span", ` · ${topic.count} entries${topic.pending ? " · Summary pending" : ""}`, "memory-meta"),
      node("span", topic.summary, "memory-summary"));
    row.append(node("time", memoryClock.format(date)), body);
    row.onclick = () => {
      selected = topic.id;
      const previous = list.querySelector(".selected");
      previous?.classList.remove("selected");
      previous?.setAttribute("aria-pressed", "false");
      row.classList.add("selected");
      row.setAttribute("aria-pressed", "true");
      showEntries(topic);
      openInspector();
    };
    days.get(day).append(row);
  }
  if (!rows.length) list.append(node("p", query ? "No matching topics." : "Waiting for journal entries…", "empty-state"));
  showEntries(active);
}

const memoryOrder = byId("memory-order");
const memoryDate = new Intl.DateTimeFormat("en-US", { dateStyle: "medium" });
const memoryClock = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const inspector = panel.closest(".inspector");
const workspace = inspector.parentElement;
const dialog = byId("memory-dialog");
const narrow = matchMedia("(max-width: 760px)");
function openInspector() {
  if (narrow.matches && !dialog.open) {
    dialog.append(inspector);
    dialog.showModal();
  }
}
byId("close-memory").onclick = () => dialog.close();
dialog.onclose = () => workspace.append(inspector);
narrow.onchange = () => dialog.close();

function selectTab(memory) {
  byId("view-chat").hidden = memory;
  byId("view-memory").hidden = byId("memory-tools").hidden = !memory;
  for (const tab of document.querySelectorAll('[role="tab"]')) {
    const active = tab.id === (memory ? "tab-memory" : "tab-chat");
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  if (memory) render();
  else showSummary();
}
for (const tab of document.querySelectorAll('[role="tab"]')) {
  tab.onclick = () => selectTab(tab.id === "tab-memory");
  tab.onkeydown = event => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const memory = event.key === "End" || (event.key !== "Home" && tab.id === "tab-chat");
    selectTab(memory);
    byId(memory ? "tab-memory" : "tab-chat").focus();
  };
}
search.oninput = render;
memoryOrder.onclick = () => {
  const ascending = memoryOrder.getAttribute("aria-pressed") !== "true";
  memoryOrder.setAttribute("aria-pressed", String(ascending));
  memoryOrder.title = ascending ? "Oldest first" : "Newest first";
  render();
};

let position = 0;
function showSummary() {
  const summaries = topics.filter(t => t.summary);
  position = Math.max(0, Math.min(position, summaries.length - 1));
  const topic = summaries[position];
  byId("pages").hidden = summaries.length < 2;
  byId("page-count").textContent = `${position + 1} / ${summaries.length}`;
  byId("previous-page").disabled = position === 0;
  byId("next-page").disabled = position >= summaries.length - 1;
  byId("display-name").textContent = topic?.title || "hippocampus";
  const summary = topic?.summary || "Waiting for the first journal summary…";
  if (byId("dialogue").textContent !== summary) {
    byId("dialogue").textContent = summary;
    byId("transcript").scrollTop = 0;
  }
  selected = (topic || topics[0])?.id;
  showEntries(topic || topics[0]);
}
byId("previous-page").onclick = () => { position--; showSummary(); };
byId("next-page").onclick = () => { position++; showSummary(); };
request("/api/profile").then(profile => {
  if (profile.photo_base64) {
    byId("landscape").src = "data:image/png;base64," + profile.photo_base64;
    byId("landscape").hidden = false;
    byId("sky").hidden = true;
  }
}).catch(() => {});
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
    const status = byId("connection");
    status.dataset.state = state.error ? "error" : state.pending || !state.checked ? "busy" : "ready";
    status.querySelector("span").textContent = state.error || (state.pending ? "Processing" : state.checked ? "Ready" : "Waiting");
    const queue = byId("consolidation-queue");
    const pending = state.topics.filter(topic => topic.pending);
    byId("queue-count").textContent = pending.length + state.pending;
    queue.replaceChildren();
    for (const topic of pending) {
      const row = node("button", "", "queue-row");
      row.append(node("time", memoryClock.format(new Date(topic.updated / 1000))),
        node("span", topic.title || `Topic #${topic.id}`, "queue-preview"),
        node("span", "Summary pending", "memory-badge"));
      row.onclick = () => {
        selected = topic.id;
        search.value = "";
        render();
        openInspector();
      };
      queue.append(row);
    }
    if (!pending.length) queue.append(node("p", state.pending ? "Embedding journal entries…" : "Queue is empty.", "empty-state"));
    if (state.latest) {
      const log = state.latest;
      byId("journal-input").textContent = `${memoryClock.format(new Date(log.timestamp / 1000))} · ${log.source} · ${log.message}`;
    }
    if (!dirty && document.activeElement !== minimum) minimum.value = state.min_score;
    byId("last-scan").textContent = state.checked
      ? new Date(state.checked * 1000).toLocaleString() : "Waiting for collector";
    if (state.error || state.pending) byId("last-scan").append(" · " + (state.error || `${state.pending} pending`));
    if (JSON.stringify(topics) !== JSON.stringify(state.topics)) {
      topics = state.topics;
      if (byId("view-memory").hidden) showSummary();
      else render();
    }
  } catch {
    byId("connection").dataset.state = "error";
    byId("connection").querySelector("span").textContent = "Disconnected";
  } finally {
    setTimeout(poll, 3000);
  }
}
showSummary();
poll();
