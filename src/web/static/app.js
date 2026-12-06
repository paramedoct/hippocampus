"use strict";

const byId = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const turns = new Map();
const emptyChat = byId("empty-chat").cloneNode(true);
const background = [];
let memory = { records: [] };
const deletingMemories = new Set();
let memoryRefresh = 0;
let cursor = 0;
let session = null;
let selection = null;
let follow = true;
let view = "chat";
let chatScrollTop = Infinity;
let busy = null;
let sending = false;
let connected = false;
let closed = false;
let draftMessage = null;
let memoryRequest = null;
const tuning = byId("recall-tuning");
let tuningEdited = false;
let tuningSaving = false;

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function duration(ms) {
  if (!Number.isFinite(ms)) return "-";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function showDuration(id, ms) {
  byId(id).textContent = Number.isFinite(ms) ? `${Math.round(ms)} ms` : "-";
}

function updateTranscript(update, forceScroll = false) {
  const transcript = byId("transcript");
  if (view !== "chat") {
    update(transcript);
    if (forceScroll) chatScrollTop = Infinity;
    return;
  }
  const atBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 90;
  update(transcript);
  if (atBottom || forceScroll) transcript.scrollTop = transcript.scrollHeight;
}

function renderDraft(text) {
  if (!text && !draftMessage) return;
  if (draftMessage?.querySelector(".bubble").textContent === text) return;
  updateTranscript((transcript) => {
    if (!text) {
      draftMessage.remove();
      draftMessage = null;
      return;
    }
    if (!draftMessage) {
      draftMessage = make("article", "message assistant draft");
      draftMessage.setAttribute("aria-live", "off");
      draftMessage.append(make("div", "message-meta", "Assistant"), make("div", "bubble"));
      transcript.append(draftMessage);
    }
    draftMessage.querySelector(".bubble").textContent = text;
  });
}

function addMessage(role, text, turn = null, limited = false) {
  byId("empty-chat")?.remove();
  const message = make("article", `message ${role === "user" ? "user" : "assistant"}`);
  const meta = make("div", "message-meta");
  meta.append(make("span", "", role === "user" ? "You" : "Assistant"));
  if (turn !== null) {
    const link = make("button", "turn-link", `#${turn}`);
    link.setAttribute("aria-label", `Inspect turn ${turn}`);
    link.type = "button";
    link.dataset.turn = turn;
    link.setAttribute("aria-pressed", String(selection === turn));
    link.addEventListener("click", () => {
      selection = turn;
      follow = false;
      renderSelection();
      if (window.matchMedia("(max-width: 760px)").matches) {
        byId("inspect-heading").scrollIntoView({ block: "start" });
      }
    });
    meta.append(link);
  }
  const bubble = make("div", "bubble");
  if (role === "assistant" && typeof renderResponse === "function") {
    renderResponse(bubble, text || "No response text");
  } else {
    bubble.textContent = text;
  }
  if (limited) bubble.append(make("span", "limit", "Output limit reached"));
  message.append(meta, bubble);
  updateTranscript((transcript) => {
    if (role === "assistant" && draftMessage) {
      draftMessage.replaceWith(message);
      draftMessage = null;
    } else {
      transcript.append(message);
    }
  }, role === "user");
}

function showError(text = "") {
  const area = byId("chat-error");
  area.hidden = !text;
  area.textContent = text;
}

function consume(event) {
  if (event.event === "context.reset") {
    byId("transcript").replaceChildren(emptyChat.cloneNode(true));
    draftMessage = null;
    turns.clear();
    selection = null;
    follow = true;
  }
  if (event.scope === "background") {
    consumeConsolidation(event);
    if (event.event !== "ollama.thinking") {
      background.push(event);
      if (background.length > 30) background.shift();
    }
  }
  if (event.event === "context.restored") {
    for (const message of event.context?.history || []) addMessage(message.role, message.content);
  }
  if (!Number.isInteger(event.turn)) return;
  if (!turns.has(event.turn)) turns.set(event.turn, []);
  turns.get(event.turn).push(event);
  if (event.event === "context.selected") {
    if (follow) selection = event.turn;
    addMessage("user", event.context?.current || "", event.turn);
  } else if (event.event === "turn.finished") {
    addMessage("assistant", event.context?.reply || "", event.turn, event.output_limit_reached);
  }
}

function addConsolidationEntry(entry) {
  byId("consolidation-empty").hidden = true;
  const log = byId("consolidation-log");
  log.prepend(entry);
  while (log.children.length > 16) log.lastElementChild.remove();
}

function consumeConsolidation(event) {
  if (event.event === "ollama.request" && event.endpoint === "/api/chat") {
    const request = event.context?.request;
    const fields = request?.format?.required || [];
    const label = fields.includes("relationship") ? "Compare episodes"
      : fields.includes("same_identity") ? "Verify summary"
      : fields.includes("summary") ? "Write consolidated memory"
      : "Classify message";
    const article = make("article", "event");
    const status = make("p", "event-summary", request?.think ? "Reasoning" : "Waiting for model");
    const input = request?.messages?.at(-1)?.content;
    if (input) {
      const details = make("details");
      details.append(make("summary", "", "Review input"), make("pre", "consolidation-text", input));
      article.append(make("strong", "event-title", label), status, details);
    } else {
      article.append(make("strong", "event-title", label), status);
    }
    const thinking = make("pre", "consolidation-text");
    const result = make("pre", "consolidation-text");
    article.append(thinking, result);
    memoryRequest = { status, thinking, result };
    addConsolidationEntry(article);
  } else if (event.event === "ollama.thinking" && memoryRequest && event.context?.text) {
    memoryRequest.thinking.append(document.createTextNode(event.context.text));
  } else if (event.endpoint === "/api/chat" && memoryRequest &&
    ["ollama.response", "ollama.error"].includes(event.event)) {
    memoryRequest.status.textContent = event.event === "ollama.error"
      ? `Request failed · ${duration(event.elapsed_ms)}`
      : `${event.stop_reason === "length" ? "Output limit reached" : "Completed"} · ${duration(event.elapsed_ms)}`;
    memoryRequest.result.textContent = event.context?.message?.content || "";
    memoryRequest = null;
  } else if (event.event === "episode.consolidated") {
    const entry = card(event);
    const comparisons = event.reviews.map((review) => `#${review.memory_id} · ${review.relationship}`);
    entry.append(make("p", "event-summary", comparisons.join(" · ")));
    addConsolidationEntry(entry);
  } else if (["episode.started", "episode.finished", "episode.postponed"].includes(event.event)) {
    addConsolidationEntry(card(event));
  }
}

function renderResponseTime(events) {
  const completed = events.find((event) => event.event === "turn.finished");
  const latest = selection !== null && selection === [...turns.keys()].at(-1);
  const total = completed?.elapsed_ms ?? (latest ? busy : null);
  showDuration("time-total", total);
  return total;
}

function renderMetrics(events) {
  const total = renderResponseTime(events);
  const calls = events.filter((event) => event.event === "ollama.response" && event.endpoint === "/api/chat");
  const sum = (key) => {
    const values = calls.map((row) => row[key]).filter(Number.isFinite);
    return values.length ? values.reduce((total, value) => total + value, 0) : null;
  };
  const prefill = sum("prefill_ms");
  const generate = sum("decode_ms");
  const other = events.some((event) => event.event === "turn.finished")
    && calls.length && Number.isFinite(total)
    ? Math.max(0, total - (prefill ?? 0) - (generate ?? 0))
    : null;
  showDuration("time-prefill", prefill);
  showDuration("time-decode", generate);
  showDuration("time-other", other);
  const cached = sum("cached_tokens");
  const tokens = sum("prompt_tokens");
  byId("status-cache").textContent = cached === null ? "-" : `${cached} / ${tokens ?? "?"}`;
}

function eventSummary(event) {
  switch (event.event) {
    case "context.selected": return `${event.messages} history messages · ${event.history_bytes} bytes · ${event.dropped_messages} dropped`;
    case "ollama.request": return `${event.endpoint}${event.message_count == null ? "" : ` · ${event.message_count} messages`}${event.tools_enabled ? " · tools on" : ""}`;
    case "ollama.response": return event.endpoint === "/api/chat"
      ? `Load ${duration(event.load_ms)} · Prefill ${duration(event.prefill_ms)} · Generate ${duration(event.decode_ms)}${event.stop_reason ? ` · ${event.stop_reason}` : ""}`
      : `${event.endpoint} · ${duration(event.elapsed_ms)}`;
    case "tool.requested": return `${event.tool} · ${event.source}`;
    case "tool.none": return "The model made no tool call";
    case "tool.rejected": return event.reason.replaceAll("_", " ");
    case "tool.followup": return `${event.tool} · ${event.memory_included ? "memory included" : "no memory included"}`;
    case "memory.search": {
      const candidates = (event.candidates || []).map(({ id, score }) => `#${id} ${score.toFixed(3)}`).join(" · ");
      const decision = event.selected == null ? event.decision.replaceAll("_", " ") : `Selected #${event.selected}`;
      return `${decision} · ${duration(event.elapsed_ms)}${candidates ? ` · ${candidates}` : ""}`;
    }
    case "memory.skipped": return event.reason.replaceAll("_", " ");
    case "memory.disabled": return "Memory disabled";
    case "episode.started": return `Reviewing turns ${event.batch_turn_ids.join(", ")}`;
    case "episode.finished": return `Turn #${event.source_turn ?? "?"} · ${event.reason === "one_off_request" ? "One-off request" : event.action} · ${duration(event.elapsed_ms)}`;
    case "episode.consolidated": return event.absorbed_id == null
      ? `Memory #${event.anchor_id} · ${event.reviews.length} compared`
      : `Memory #${event.absorbed_id} merged into #${event.retained_id}`;
    case "episode.proposal": return event.action;
    case "episode.postponed": return event.error_type;
    case "turn.finished": return `${duration(event.elapsed_ms)} total · ${event.eligible_for_next_context ? "in next context" : "excluded from next context"}${event.output_limit_reached ? " · output limit reached" : ""}`;
    default: return event.elapsed_ms == null ? "" : duration(event.elapsed_ms);
  }
}

function card(event) {
  const kind = event.scope === "background" ? "background" : event.event.split(".")[0];
  const node = make("article", "event");
  const header = make("div", "event-head");
  const badge = make("span", "event-badge", kind === "ollama" ? "Model" : kind);
  badge.dataset.kind = kind;
  header.append(make("span", "event-title", event.event), badge);
  node.append(header);
  const summary = eventSummary(event);
  if (summary) node.append(make("p", "event-summary", summary));
  return node;
}

function expandable(label, key, content) {
  const detail = make("details", "detail");
  detail.dataset.key = key;
  detail.append(make("summary", "", label), content);
  return detail;
}

function rawDetail(label, key, data) {
  return expandable(label, key, make("pre", "", JSON.stringify(data, null, 2)));
}

function replacePanel(panel, nodes) {
  const previous = new Map([...panel.querySelectorAll("details")].map((part) => [part.dataset.key, part.open]));
  panel.replaceChildren(...nodes);
  for (const part of panel.querySelectorAll("details")) {
    if (previous.has(part.dataset.key)) part.open = previous.get(part.dataset.key);
  }
}

function renderTurn(events) {
  const nodes = [];
  const find = (name) => events.find((event) => event.event === name);
  const tool = find("tool.requested");
  const search = find("memory.search");
  const followup = find("tool.followup");
  const rejected = find("tool.rejected");
  const finished = find("turn.finished");
  const jobs = background.filter((event) => event.event.startsWith("episode."));
  const job = jobs.filter((event) => event.event !== "episode.proposal").at(-1);

  const recallStatus = byId("status-recall");
  recallStatus.textContent = "-";
  recallStatus.dataset.state = "";
  const toolValue = byId("status-tool");
  toolValue.hidden = !tool;

  if (events.length) {
    const disabled = find("memory.disabled");
    const selected = search?.selected != null;
    const candidates = search?.candidates || [];
    const selectedReference = search?.context?.selected_excerpt?.reference
      ?? candidates.find(({ id }) => id === search?.selected)?.reference;
    const status = selected ? `Recalled ${selectedReference ?? `#${search.selected}`}`
      : search?.status === "error" ? "Search failed"
      : search?.decision === "below_min_score" ? "Low score"
      : search?.decision === "ambiguous_scores" ? "Close scores"
      : search ? "No match"
      : disabled ? "Recall off"
      : finished || rejected ? "No recall"
      : tool ? "Searching…" : "Recall pending";
    recallStatus.textContent = Number.isFinite(search?.elapsed_ms)
      ? `${status} · ${duration(search.elapsed_ms)}` : status;
    recallStatus.dataset.state = selected ? "hit"
      : search?.status === "error" ? "error"
      : !search && !disabled && !finished && !rejected ? "busy" : "";
    const recall = make("div", "recall-details");
    const excerpt = search?.context?.selected_excerpt?.text;
    if (excerpt) recall.append(make("blockquote", "recall-excerpt", excerpt));
    if (followup) recall.append(make("p", "memory-meta", followup.memory_included ? "Sent to model" : "No memory sent"));
    if (candidates.length) {
      recall.append(make("h4", "score-label", "Cosine similarity · −1 to 1"));
      if (Number.isFinite(search.min_score) && Number.isFinite(search.min_gap)) {
        recall.append(make("p", "memory-meta", `Minimum score ${search.min_score} · minimum gap ${search.min_gap}`));
      }
      for (const { id, reference, score } of candidates) {
        const row = make("div", "score-row");
        row.dataset.selected = String(id === search.selected);
        const label = reference ?? `#${id}`;
        const bar = make("meter");
        bar.min = -1;
        bar.max = 1;
        bar.value = score;
        bar.setAttribute("aria-label", `Memory ${label} cosine similarity`);
        row.append(make("span", "", label), bar, make("span", "", score.toFixed(3)));
        recall.append(row);
      }
    }
    if (recall.childElementCount) nodes.push(expandable("Recall details", `recall-${selection}`, recall));
    toolValue.textContent = rejected ? "Rejected" : tool
      ? (tool.source === "model" ? "Tool call" : "Fallback") : "";
    toolValue.dataset.state = rejected ? "error" : "";
    toolValue.title = tool?.tool ?? "";
  }

  const backgroundStatus = job?.event === "episode.started" ? "Reviewing turns"
    : job?.event === "episode.postponed" ? "Postponed"
    : job?.reason === "one_off_request" ? "Skipped · one-off request"
    : job?.event === "episode.consolidated" ? (job.absorbed_id == null ? "Episodes reviewed" : "Episodes merged")
    : job?.event === "episode.finished" ? job.action.replaceAll("_", " ") : "Idle";
  const backgroundValue = byId("status-background");
  backgroundValue.textContent = backgroundStatus;
  backgroundValue.dataset.state = job?.event === "episode.started" ? "busy" : "";

  if (events.length) {
    const log = make("div", "event-log");
    log.append(...events.map((event, index) => {
      const entry = card(event);
      if (event.context && /^(memory|tool)\./.test(event.event)) {
        entry.append(rawDetail("Details", `event-${selection}-${index}`, event.context));
      }
      return entry;
    }));
    nodes.push(expandable("Event log", `trace-${selection}`, log));
  }
  replacePanel(byId("turn-details"), nodes);
}

function renderMemory() {
  const search = byId("memory-filter").value.trim().toLowerCase();
  const fits = (...values) => values.join(" ").toLowerCase().includes(search);
  const labelFor = (record) => record.reference ?? `#${record.id}`;
  const records = memory.records.filter((item) => fits(
    labelFor(item), item.text, item.kind, item.speaker, item.id, item.spoken_at,
    item.event_date, item.event_time, item.event_timezone, item.subject_kind, item.related_subject,
    item.mentioned_subjects?.join(" "),
  ));
  const activeKinds = ["manual", "episode", "fact", "preference", "impression"];
  const active = records.filter((item) => activeKinds.includes(item.kind));
  const sources = records.filter((item) => item.kind === "source");
  const archived = records.filter((item) => item.kind !== "source" && !activeKinds.includes(item.kind));
  function memoryCard(record) {
    const item = make("article", "memory-record");
    const heading = make("div", "memory-head");
    const identity = make("div", "memory-identity");
    const tags = make("div", "memory-tags");
    const label = labelFor(record);
    tags.append(make(record.subject_id == null ? "h3" : "h4", "memory-title", record.key ?? label));
    if (record.kind) tags.append(make("span", "memory-kind", record.kind));
    identity.append(tags);
    const remove = make("button", "pill follow memory-delete", "Delete");
    remove.type = "button";
    remove.disabled = deletingMemories.has(record.id);
    remove.setAttribute("aria-label", `Delete memory ${label}`);
    remove.addEventListener("click", () => deleteMemory(record.id, label, remove));
    heading.append(identity, remove);
    const fields = make("dl", "memory-fields");
    for (const [label, value] of [
      ["Value", record.text],
      ["Related subject", record.related_subject],
      ["Mentions", record.mentioned_subjects?.join(", ") || null],
      ["Speaker", record.speaker],
      ["Spoken at", record.spoken_at],
      ["Event date", record.event_date],
      ["Event time", record.event_time],
      ["Event timezone", record.event_timezone],
    ]) {
      if (value == null) continue;
      fields.append(make("dt", "", label), make("dd", "", value));
    }
    item.append(heading, fields);
    return item;
  }
  const subjects = new Map();
  const standalone = [];
  for (const record of active) {
    if (record.subject_id == null) {
      standalone.push(record);
      continue;
    }
    if (!subjects.has(record.subject_id)) subjects.set(record.subject_id, []);
    subjects.get(record.subject_id).push(record);
  }
  const nodes = [];
  for (const group of subjects.values()) {
    const [first] = group;
    const section = make("section", "memory-subject");
    const title = make("h3", "memory-subject-title", first.subject);
    if (first.subject_kind) title.append(make("span", "memory-kind", first.subject_kind));
    const members = make("div", "memory-records");
    members.append(...group.map(memoryCard));
    section.append(title, members);
    nodes.push(section);
  }
  nodes.push(...standalone.map(memoryCard));
  if (!records.length) {
    nodes.push(make("p", "empty-state", search ? "No matching memories." : "No memories yet."));
  }
  const panel = byId("memory-list");
  for (const [kind, title, description, group] of [
    ["source", "Source messages", "Used when organized memories have no match", sources],
    ["archive", "Archive", "Excluded from recall", archived],
  ]) {
    if (!group.length) continue;
    const list = make("div", "memory-records");
    list.append(...group.map(memoryCard));
    const archive = make("details", "memory-archive");
    archive.dataset.kind = kind;
    const summary = make("summary", "", title);
    summary.append(make("span", "memory-meta", description), make("span", "memory-count", String(group.length)));
    archive.append(summary, list);
    archive.open = Boolean(search) || Boolean(panel.querySelector(`details[data-kind="${kind}"]`)?.open);
    nodes.push(archive);
  }
  panel.replaceChildren(...nodes);
}

async function refreshMemory() {
  const request = ++memoryRefresh;
  const response = await fetch("/api/memories");
  const snapshot = response.ok ? await response.json() : null;
  if (request !== memoryRefresh) return;
  if (!snapshot) {
    byId("memory-list").replaceChildren(make("p", "empty-state", "Unable to read stored memories."));
    return;
  }
  memory = snapshot;
  renderMemory();
}

async function deleteMemory(id, label, button) {
  if (deletingMemories.has(id) || !window.confirm(`Delete memory ${label}?`)) return;
  deletingMemories.add(id);
  button.disabled = true;
  const status = byId("memory-action-status");
  status.hidden = false;
  status.textContent = `Deleting memory ${label}…`;
  try {
    const response = await fetch(`/api/memories/${id}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) {
      throw new Error((await response.json()).error);
    }
    memoryRefresh += 1;
    memory.records = memory.records.filter((record) => record.id !== id);
    status.textContent = response.ok ? `Deleted memory ${label}.` : `Memory ${label} was already removed.`;
  } catch (error) {
    status.textContent = error.message || "Unable to delete the memory.";
  } finally {
    deletingMemories.delete(id);
    renderMemory();
  }
}

function renderSelection() {
  const events = turns.get(selection) || [];
  byId("selection").textContent = selection === null ? "" : `#${selection}`;
  byId("follow").setAttribute("aria-pressed", String(follow));
  for (const button of document.querySelectorAll(".turn-link")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.turn) === selection));
  }
  renderMetrics(events);
  renderTurn(events);
}

function selectTab(name, focus = false) {
  if (view === name) return;
  const transcript = byId("transcript");
  if (view === "chat") {
    const atBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 90;
    chatScrollTop = atBottom ? Infinity : transcript.scrollTop;
  }
  view = name;
  for (const tab of tabs) {
    const active = tab.id === `tab-${name}`;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !active;
    if (active && focus) tab.focus();
  }
  if (name === "chat") transcript.scrollTop = Math.min(chatScrollTop, transcript.scrollHeight);
  if (name === "memory") refreshMemory().catch(() => {
    byId("memory-list").replaceChildren(make("p", "empty-state", "Unable to read stored memories."));
  });
}

function renderConnection() {
  const indicator = byId("connection");
  indicator.dataset.state = !connected || closed ? "error" : busy !== null ? "busy" : "ready";
  indicator.querySelector("span").textContent = !connected ? "Disconnected" : closed ? "Stopped" : busy !== null ? "Generating" : "Ready";
  const unavailable = sending || !connected || closed || busy !== null;
  byId("new-conversation").disabled = unavailable;
  tuning.querySelector("button").disabled = unavailable || tuningSaving;
  byId("send").disabled = unavailable || !byId("message").value.trim();
}

function renderHostMetrics(metrics) {
  const gib = (bytes) => (bytes / 2 ** 30).toFixed(1);
  const { ram_used_bytes: used, ram_total_bytes: total, cpu_temp_c: temperature } = metrics || {};
  byId("host-ram").textContent = Number.isFinite(used) && Number.isFinite(total)
    ? `${gib(used)} / ${gib(total)} GiB` : "-";
  byId("host-temp").textContent = Number.isFinite(temperature) ? `${temperature.toFixed(1)} °C` : "-";
}

async function poll() {
  try {
    const response = await fetch(`/api/state?after=${cursor}`, { signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("Inspector disconnected.");
    const state = await response.json();
    connected = true;
    closed = state.closed;
    busy = state.busy_ms;
    byId("model").textContent = state.model;
    renderHostMetrics(state.host_metrics);
    if (state.recall_settings && !tuningEdited && !tuningSaving) {
      tuning.elements.namedItem("min_score").value = state.recall_settings.min_score;
      tuning.elements.namedItem("min_gap").value = state.recall_settings.min_gap;
    }
    if (state.error) showError(state.error);
    else if (closed) showError("The chat has stopped. Restart the local inspector.");
    if (session !== null && state.session !== session) {
      location.reload();
      return;
    }
    session = state.session;
    cursor = state.cursor;
    for (const event of state.events) consume(event);
    renderDraft(state.draft || "");
    if (state.events.length) {
      renderSelection();
      if (view === "memory" && state.events.some((event) =>
        ["episode.finished", "profile.consolidated", "turn.finished"].includes(event.event)
        || (event.event === "episode.consolidated" && event.absorbed_id != null))) {
        refreshMemory().catch(() => {});
      }
    } else {
      renderMetrics(turns.get(selection) || []);
    }
  } catch (error) {
    renderHostMetrics(null);
    console.warn("Unable to update live chat state", error);
    connected = false;
  } finally {
    renderConnection();
    window.setTimeout(poll, busy !== null ? 150 : 850);
  }
}

byId("follow").addEventListener("click", () => {
  follow = !follow;
  if (follow) selection = [...turns.keys()].at(-1) ?? null;
  renderSelection();
});
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab.id.slice(4)));
  tab.addEventListener("keydown", (event) => {
    const offsets = { ArrowLeft: -1, ArrowRight: 1 };
    let target;
    if (event.key === "Home") target = tabs[0];
    else if (event.key === "End") target = tabs.at(-1);
    else if (event.key in offsets) target = tabs[(index + offsets[event.key] + tabs.length) % tabs.length];
    else return;
    event.preventDefault();
    selectTab(target.id.slice(4), true);
  });
});
byId("memory-filter").addEventListener("input", renderMemory);
byId("message").addEventListener("input", renderConnection);
byId("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!byId("send").disabled) byId("composer").requestSubmit();
  }
});
async function submitChatAction(path, payload) {
  const input = byId("message");
  sending = true;
  showError();
  renderConnection();
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || "Unable to update the conversation.");
    if (!payload.message || input.value.trim() === payload.message) input.value = "";
    busy = 0;
    input.focus();
  } catch (error) {
    showError(error.message);
  } finally {
    sending = false;
    renderConnection();
  }
}

byId("new-conversation").addEventListener("click", () => {
  if (byId("new-conversation").disabled) return;
  selectTab("chat");
  submitChatAction("/api/conversation/new", {});
});
byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const message = byId("message").value.trim();
  if (message && !byId("send").disabled) submitChatAction("/api/messages", { message });
});
tuning.addEventListener("input", () => {
  tuningEdited = true;
  byId("tuning-status").textContent = "";
});
tuning.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = tuning.querySelector("button");
  if (button.disabled) return;
  const fields = tuning.querySelectorAll("input");
  const settings = Object.fromEntries([...fields].map((field) => [field.name, field.valueAsNumber]));
  const status = byId("tuning-status");
  tuningSaving = true;
  fields.forEach((field) => { field.disabled = true; });
  renderConnection();
  try {
    const response = await fetch("/api/recall/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    tuningEdited = false;
    status.textContent = "Saved. Applies to the next message.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    tuningSaving = false;
    fields.forEach((field) => { field.disabled = false; });
    renderConnection();
  }
});
renderSelection();
poll();
