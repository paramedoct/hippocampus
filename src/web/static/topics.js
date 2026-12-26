"use strict";

const byId = id => document.getElementById(id);
const search = byId("memory-search");
const minimum = byId("minimum");
const list = byId("topics");
const panel = byId("topic-detail");
const displayName = byId("display-name");
const profileEditor = byId("profile-editor");
const profileName = byId("profile-name");
const profileError = byId("profile-error");
const queuePanel = byId("consolidation-queue");
const queueCount = byId("queue-count");
let topics = [];
let compactions = [];
let selected = null;
let dirty = false;
let processingPhase = "idle";
let currentTopicId = null;
let lastProcessing = null;

function node(tag, text, style = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = style;
  return el;
}

async function request(path, options = {}) {
  const response = await fetch(path, { signal: AbortSignal.timeout(5000), ...options });
  if (!response.ok) throw new Error("Request failed");
  return response.json();
}

const entriesDialog = byId("entries-dialog");
const entryClock = new Intl.DateTimeFormat("en-GB", { timeStyle: "medium" });

function showEntries(path, title) {
  const content = byId("entries-content");
  const status = byId("entries-status");
  const more = byId("entries-more");
  const records = node("ol", "");
  content.replaceChildren(records);
  content.scrollTop = 0;
  byId("entries-title").textContent = title;
  let before = null;
  let total;
  async function load() {
    more.hidden = true;
    status.textContent = "Loading entries…";
    try {
      const page = await request(before ? `${path}?before=${before}` : path);
      if (!records.isConnected) return;
      total ??= page.total;
      for (const entry of page.entries) {
        const date = new Date(entry.timestamp / 1000);
        const row = node("li", "");
        row.append(
          node("time", `${memoryDate.format(date)} · ${entryClock.format(date)}`, "memory-meta"),
          node("strong", entry.source),
          node("p", entry.message || "[empty message]"),
        );
        records.append(row);
      }
      before = page.before;
      const shown = records.childElementCount;
      status.textContent = `${shown} of ${total} · Newest first`;
      if (!before && shown < total) status.textContent += " · Earlier entries were not retained.";
      more.textContent = "Load older entries";
      more.hidden = !before;
    } catch {
      if (!records.isConnected) return;
      status.textContent = "Unable to load entries.";
      more.textContent = "Retry";
      more.hidden = false;
    }
  }
  more.onclick = load;
  entriesDialog.showModal();
  load();
}

function entryButton(count, open) {
  const button = node("button", `${count} ${count === 1 ? "entry" : "entries"}`, "entry-link");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  button.onclick = open;
  return button;
}

function showTopicEntries(id) {
  showEntries(`/api/topics/${id}/entries`, `Topic #${id} · Journal entries`);
}

function render() {
  const query = search.value.trim().toLowerCase();
  const rows = topics.filter(t =>
    `${t.summary} ${t.id} ${t.count}`.toLowerCase().includes(query));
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
    const row = node("div", "", "memory-record topic-row");
    row.classList.toggle("selected", topic.id === selected);
    const summary = node("button", topic.summary || `Topic #${topic.id}`, "memory-summary");
    summary.setAttribute("aria-pressed", String(topic.id === selected));
    function select() {
      selected = topic.id;
      const previous = list.querySelector(".selected");
      previous?.classList.remove("selected");
      previous?.querySelector(".memory-summary").setAttribute("aria-pressed", "false");
      row.classList.add("selected");
      summary.setAttribute("aria-pressed", "true");
      renderTopicDetail(topic);
    }
    summary.onclick = () => {
      select();
      openInspector();
    };
    const body = node("div", "");
    const meta = node("div", "", "memory-meta");
    meta.append(entryButton(topic.count, () => {
      select();
      showTopicEntries(topic.id);
    }), ` · ${topic.compactions} compactions`);
    body.append(summary, meta);
    row.append(node("time", memoryClock.format(date)), body);
    days.get(day).append(row);
  }
  if (!rows.length) list.append(node("p", query ? "No matching topics." : "Waiting for journal entries…", "empty-state"));
  renderQueue();
  renderTopicDetail(topics.find(t => t.id === selected));
}

function renderQueue() {
  const queued = topics.filter(topic => topic.pending);
  const remaining = Number(lastProcessing?.consolidation_remaining || 0);
  queueCount.textContent = remaining
    ? `${remaining} entries remaining`
    : queued.length ? `${queued.length} topics` : "";
  queuePanel.replaceChildren();
  for (const topic of queued) {
    const row = node("button", "", "queue-row");
    row.type = "button";
    row.dataset.id = topic.id;
    row.setAttribute("aria-pressed", String(topic.id === selected));
    const info = node("span", "", "queue-info");
    info.append(
      node("span", topic.summary || `Topic #${topic.id}`, "queue-preview"),
      node("span", `${topic.pending_entries} entries remaining · ${topic.count} total`, "memory-meta"),
    );
    const processing = processingPhase === "compacting" && topic.id === currentTopicId;
    const badge = node("span", processing ? "Processing" : "Queued", "memory-badge");
    badge.dataset.state = processing ? "processing" : "queued";
    row.append(node("time", memoryClock.format(new Date(topic.updated / 1000))), info, badge);
    row.onclick = () => {
      selected = topic.id;
      search.value = "";
      render();
      openInspector();
    };
    queuePanel.append(row);
  }
  const activeEntries = Number(lastProcessing?.batch_entries || 0);
  if (activeEntries || remaining) {
    const row = node("div", "", "queue-row queue-current");
    const info = node("span", "", "queue-info");
    info.append(
      node("span", activeEntries ? "Current journal batch" : "Waiting journal entries", "queue-preview"),
      node("span", `${activeEntries || remaining} entries ${activeEntries ? "in progress" : "waiting"}`, "memory-meta"),
    );
    const badge = node("span", activeEntries ? "Processing" : "Queued", "memory-badge");
    badge.dataset.state = activeEntries ? "processing" : "queued";
    row.append(info, badge);
    queuePanel.prepend(row);
  }
  if (!queued.length && !activeEntries && !remaining) {
    queuePanel.append(node("p", "Queue is empty.", "empty-state"));
  }
}

function formatTimestamp(value) {
  if (!Number.isFinite(Number(value))) return "-";
  return `${memoryDate.format(new Date(Number(value) * 1000))} · ${memoryClock.format(new Date(Number(value) * 1000))}`;
}

function renderTopicDetail(topic) {
  byId("topic-inspector-title").textContent = topic ? `Topic #${topic.id}` : "Topic details";
  byId("topic-inspector-summary").textContent = topic?.summary || "Select a topic to inspect it.";
  byId("topic-entry-count").textContent = topic ? topic.count : "-";
  byId("topic-entry-count").disabled = !topic;
  byId("topic-entry-count").onclick = topic ? () => showTopicEntries(topic.id) : null;
  byId("topic-compaction-count").textContent = topic ? topic.compactions : "-";
  byId("topic-last-compacted").textContent = formatTimestamp(topic?.last_compacted_at);

  const related = byId("topic-related");
  related.replaceChildren();
  if (!topic?.related?.length) {
    related.append(node("li", topic ? "No other topic to compare." : "-", "empty-state"));
  } else {
    for (const match of topic.related.slice(0, 5)) {
      const other = topics.find(item => item.id === match.id);
      const row = node("li", "", "topic-related-row");
      row.append(
        node("span", `Topic #${match.id}`, "topic-related-name"),
        node("span", other?.summary || "Unknown topic", "topic-related-summary"),
        node("strong", Number(match.score).toFixed(4), "topic-related-score"),
      );
      related.append(row);
    }
  }

  const history = byId("topic-compactions");
  history.replaceChildren();
  if (!compactions.length) {
    history.append(node("p", "No compaction has completed yet.", "empty-state"));
  } else {
    for (const item of compactions.slice(0, 5)) {
      const row = node("article", "", "topic-compaction");
      const heading = node("header", `Topic #${item.topic_id} · `, "topic-compaction-heading");
      heading.append(entryButton(item.input_count, () => showEntries(
        `/api/compactions/${item.id}/entries`, `Topic #${item.topic_id} · Compaction #${item.id}`,
      )));
      row.append(
        heading,
        node("p", item.summary, "topic-compaction-summary"),
        node("span", `${formatTimestamp(item.at)} · ${Number(item.duration_ms).toFixed(1)} ms`, "memory-meta"),
      );
      history.append(row);
    }
  }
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
  const summary = topic?.summary || "Waiting for the first journal summary…";
  if (byId("dialogue").textContent !== summary) {
    byId("dialogue").textContent = summary;
    byId("transcript").scrollTop = 0;
  }
  selected = (topic || topics[0])?.id;
}
byId("previous-page").onclick = () => { position--; showSummary(); };
byId("next-page").onclick = () => { position++; showSummary(); };
request("/api/profile").then(profile => {
  displayName.textContent = profile.display_name;
  if (profile.photo_base64) {
    byId("landscape").src = "data:image/png;base64," + profile.photo_base64;
    byId("landscape").hidden = false;
    byId("sky").hidden = true;
  }
}).catch(() => {});
async function saveProfile(changes) {
  const response = await fetch("/api/profile", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(changes),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Unable to save the profile.");
  return result;
}
displayName.onclick = () => {
  profileName.value = displayName.textContent;
  profileError.hidden = true;
  profileEditor.showModal();
  profileName.select();
};
async function saveName() {
  const name = profileName.value.trim();
  if (!name || [...name].length > 32) {
    profileError.textContent = "Enter a display name of 1–32 characters.";
    profileError.hidden = false;
    profileName.focus();
    return;
  }
  const controls = profileEditor.querySelectorAll("input, button");
  controls.forEach(control => control.disabled = true);
  try {
    const result = await saveProfile({display_name: name});
    displayName.textContent = result.display_name;
    profileEditor.close();
  } catch (error) {
    profileError.textContent = error.message;
    profileError.hidden = false;
  } finally {
    controls.forEach(control => control.disabled = false);
  }
}
byId("profile-cancel").onclick = () => profileEditor.close();
byId("profile-save").onclick = saveName;
profileName.onkeydown = event => {
  if (event.key === "Enter" && !event.isComposing) saveName();
};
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
    status.dataset.state = state.error ? "error" : "ready";
    status.querySelector("span").textContent = state.error || "Ready";
    byId("status-journal").textContent = state.error
      ? state.error
      : state.checked
        ? `Watching · ${memoryClock.format(new Date(state.checked * 1000))}`
        : "Waiting";
    byId("status-recall").textContent = `${state.topics.length} topics · threshold ${Number(state.min_score).toFixed(2)}`;
    const work = state.processing || {};
    const phase = work.phase || "idle";
    processingPhase = phase;
    currentTopicId = work.topic_id;
    lastProcessing = work;
    const elapsed = Number(work.elapsed_ms);
    const response = Number(work.last_response_ms);
    byId("time-total").textContent = phase === "compacting"
      ? `Generating · ${(elapsed / 1000).toFixed(1)} s`
      : Number.isFinite(response) ? `${(response / 1000).toFixed(1)} s` : "-";
    byId("status-background").textContent = state.error || phase === "error"
      ? "Error" : phase === "embedding" ? "Embedding" : phase === "compacting" ? "Compacting" : "Idle";
    byId("status-backlog").textContent = `${Number(work.backlog_entries || 0)} entries`;
    const queuedTopics = state.topics.filter(topic => topic.pending).length;
    const remaining = Number(work.consolidation_remaining || 0);
    byId("status-consolidation").textContent = state.error || phase === "error"
      ? state.error || "Error"
      : remaining ? `${queuedTopics} topics · ${remaining} entries remaining` : "Empty";
    const activeTopic = topics.find(topic => topic.id === work.topic_id);
    const activeLabel = activeTopic?.summary
      ? activeTopic.summary.slice(0, 42)
      : `Topic #${work.topic_id ?? "?"}`;
    byId("status-work").textContent = phase === "embedding"
      ? `Embedding · ${work.batch_entries || 0} entries`
      : phase === "compacting"
        ? `Compacting · ${activeLabel} · ${work.topic_entries || 0} entries`
        : phase === "error" ? "Paused" : "Idle";
    if (!dirty && document.activeElement !== minimum) minimum.value = state.min_score;
    const changed = JSON.stringify(topics) !== JSON.stringify(state.topics)
      || JSON.stringify(compactions) !== JSON.stringify(state.compactions);
    compactions = Array.isArray(state.compactions) ? state.compactions : [];
    if (changed) {
      topics = state.topics;
      if (byId("view-memory").hidden) showSummary();
      else render();
    } else renderTopicDetail(topics.find(t => t.id === selected));
    renderQueue();
  } catch {
    byId("connection").dataset.state = "error";
    byId("connection").querySelector("span").textContent = "Disconnected";
  } finally {
    setTimeout(poll, 3000);
  }
}
showSummary();
poll();
