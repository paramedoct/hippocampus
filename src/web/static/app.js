"use strict";

const byId = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const turns = new Map();
const emptyChat = byId("empty-chat").cloneNode(true);
let memory = { records: [] };
const deletingMemories = new Set();
const memoryEditor = byId("memory-editor");
let editedMemory = null;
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
let consolidation = null;
let consolidationEvent = null;
const tuning = byId("recall-tuning");
let tuningEdited = false;
let tuningSaving = false;
const promptForm = byId("system-prompt-form");
const promptText = byId("system-prompt-text");
const promptSave = byId("system-prompt-save");
const promptRemove = byId("system-prompt-remove");
const promptStatus = byId("system-prompt-status");
let savedPrompt = null;
let promptEdited = false;
let promptSaving = false;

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
      const meta = make("div", "message-meta");
      addAgentProfile(draftMessage, meta);
      draftMessage.append(meta, make("div", "bubble"));
      transcript.append(draftMessage);
    }
    draftMessage.querySelector(".bubble").textContent = text;
  });
}

function addMessage(role, text, turn = null, limited = false) {
  byId("empty-chat")?.remove();
  const message = make("article", `message ${role === "user" ? "user" : "assistant"}`);
  const meta = make("div", "message-meta");
  if (role === "user") meta.append(make("span", "", "You"));
  else addAgentProfile(message, meta);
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

const consolidationStages = [
  ["source", "Original conversation"],
  ["summary", "1st compact"],
  ["entities", "Entity extraction"],
  ["merge", "2nd compact"],
];

const consolidationClock = new Intl.DateTimeFormat("sv-SE", {
  dateStyle: "short", timeStyle: "medium", hourCycle: "h23",
});

function consolidationTime(value, fallback = "Conversation") {
  const date = new Date(value ?? NaN);
  if (!Number.isFinite(date.getTime())) return document.createTextNode(fallback);
  const time = make("time", "", consolidationClock.format(date));
  time.dateTime = value;
  return time;
}

function showStageContent(stage, content) {
  if (!stage.details.parentNode) {
    stage.details.firstElementChild.append(stage.heading);
    stage.row.append(stage.details);
  }
  stage.content.append(content);
}

function setStage(stage, state, label) {
  stage.row.dataset.state = state;
  stage.status.textContent = label;
  if (state === "running") stage.row.setAttribute("aria-current", "step");
  else stage.row.removeAttribute("aria-current");
}

function consolidationText(label, text) {
  const block = make("div", "consolidation-block");
  block.append(make("h4", "", label), make("p", "consolidation-text", text));
  return block;
}

function conversationInput({ conversation = [], earlier = [] }) {
  const content = document.createDocumentFragment();
  for (const [index, turn] of [...earlier, ...conversation].entries()) {
    const item = make("div", "consolidation-turn");
    const meta = make("p", "memory-meta");
    if (index < earlier.length) meta.append("Context · ");
    meta.append(consolidationTime(turn.spoken_at, ""));
    item.append(meta, consolidationText("User", turn.user));
    if (turn.assistant != null) item.append(consolidationText("Assistant", turn.assistant));
    content.append(item);
  }
  return content;
}

function startConsolidation(event) {
  const { turn_id: id, turns: count, legacy, context } = event;
  const log = byId("consolidation-log");
  const article = make("article", "consolidation-job");
  const header = make("header", "consolidation-header");
  const title = make("h3");
  title.append(consolidationTime(context?.conversation?.[0]?.spoken_at ?? event.at));
  const status = make("span", "consolidation-status", "Processing");
  status.setAttribute("role", "status");
  status.dataset.state = "running";
  header.append(title, status);
  const flow = make("ol", "consolidation-flow");
  const stages = new Map();
  for (const [key, label] of consolidationStages) {
    const row = make("li", "consolidation-stage");
    const heading = make("span", "consolidation-stage-heading");
    const stageStatus = make("span", "consolidation-status");
    heading.append(make("span", "consolidation-stage-title", label), stageStatus);
    const details = make("details", "consolidation-details");
    const content = make("div", "consolidation-content");
    details.append(make("summary"), content);
    row.append(heading);
    flow.append(row);
    const stage = { row, heading, status: stageStatus, details, content };
    stages.set(key, stage);
    setStage(stage, "pending", "Pending");
  }
  const source = stages.get("source");
  setStage(source, "complete", `${count} ${count === 1 ? "turn" : "turns"}`);
  if (context) {
    showStageContent(source, conversationInput(context));
  }
  if (legacy) setStage(stages.get("summary"), "skipped", "Skipped · legacy turn");
  article.append(header, flow);
  byId("consolidation-empty").hidden = true;
  log.prepend(article);
  while (log.children.length > 16) log.lastElementChild.remove();
  return { id, stages, status, active: null, records: new Map() };
}

function updateConsolidationStage(job, event) {
  const stage = job.stages.get(event.stage);
  if (!stage) return;
  if (event.status === "running") {
    job.active = stage;
    setStage(stage, "running", "Running");
    return;
  }
  job.active = null;
  let label = "Complete";
  if (event.stage === "summary" && event.context) {
    showStageContent(stage, make("p", "consolidation-text", event.context.text || "No summary generated."));
  } else if (event.stage === "entities" && event.context) {
    const memories = event.context.memories;
    label = memories.length ? `${memories.length} ${memories.length === 1 ? "entity" : "entities"}` : "No memories extracted";
    for (const { entity, text } of memories) {
      showStageContent(stage, consolidationText(entity, text || "Forget this memory"));
    }
  } else if (event.stage === "merge") {
    label = job.records.size ? "Complete" : "No memories to merge";
    job.status.textContent = "Awaiting save";
  }
  setStage(stage, "complete", label);
}

function updateConsolidationRecord(job, event) {
  const stage = job.stages.get("merge");
  const { entity, context } = event;
  if (event.status === "running" && context) {
    const record = make("div", "consolidation-record");
    const inputs = make("div", "consolidation-inputs");
    inputs.append(
      consolidationText("Existing memory", context.existing ?? "No existing memory"),
      consolidationText("New memory", context.new || "Forget this memory"),
    );
    record.append(make("h4", "", entity), inputs);
    showStageContent(stage, record);
    job.records.set(entity, record);
    setStage(stage, "running", event.compact ? `Compacting ${entity}` : `Reviewing ${entity}`);
  } else if (event.status === "complete" && context) {
    const actions = { add: "Add", replace: "Update", remove: "Remove", unchanged: "No change" };
    const label = `Result · ${actions[event.action]}`;
    job.records.get(entity)?.append(consolidationText(label, context.text || "No memory remains"));
  }
}

function consumeConsolidation(event) {
  if (event.event.startsWith("memory.extraction_")) consolidationEvent = event;
  if (event.event === "memory.extraction_started") {
    consolidation = startConsolidation(event);
  } else if (consolidation && event.event === "memory.consolidation_stage") {
    updateConsolidationStage(consolidation, event);
  } else if (consolidation && event.event === "memory.consolidation_record") {
    updateConsolidationRecord(consolidation, event);
  } else if (consolidation && event.turn_id === consolidation.id) {
    if (event.event === "memory.extraction_finished") {
      const count = event.changes;
      consolidation.status.textContent = count ? `${count} ${count === 1 ? "change" : "changes"} saved` : "No changes";
      consolidation.status.dataset.state = "complete";
      consolidation = null;
    } else if (event.event === "memory.extraction_postponed") {
      consolidation.status.textContent = `Retry pending · ${event.error_type}`;
      consolidation.status.dataset.state = "error";
      if (consolidation.active) setStage(consolidation.active, "error", "Interrupted");
      consolidation = null;
    }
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
  const searches = events.filter((event) => event.event === "memory.search");
  const search = searches[0];
  const followup = find("tool.followup");
  const rejected = find("tool.rejected");
  const finished = find("turn.finished");
  const job = consolidationEvent;

  const recallStatus = byId("status-recall");
  recallStatus.textContent = "-";
  recallStatus.dataset.state = "";
  const toolValue = byId("status-tool");
  toolValue.hidden = !tool;

  if (events.length) {
    const disabled = find("memory.disabled");
    const hits = searches.filter((event) => event.selected != null).length;
    const included = search?.included || [];
    const selected = included.length > 0 || hits > 0 || followup?.memory_included;
    const candidates = search?.candidates || [];
    const selectedReference = search?.context?.selected_excerpt?.reference
      ?? candidates.find(({ id }) => id === search?.selected)?.reference;
    const status = searches.length > 1 ? `${hits} of ${searches.length} lookups matched`
      : included.length ? `Retrieved ${included.length}`
      : search?.selected != null ? `Recalled ${selectedReference ?? `#${search.selected}`}`
      : selected ? "Recalled"
      : search?.status === "error" ? "Search failed"
      : search?.decision === "below_min_score" ? "Low score"
      : search?.decision === "ambiguous_scores" ? "Close scores"
      : search ? "No match"
      : disabled ? "Recall off"
      : finished || rejected ? "No recall"
      : tool ? "Searching…" : "Recall pending";
    const searchTime = searches.reduce((sum, event) => sum + (event.elapsed_ms ?? 0), 0);
    recallStatus.textContent = searches.length ? `${status} · ${duration(searchTime)}` : status;
    recallStatus.dataset.state = selected ? "hit"
      : search?.status === "error" ? "error"
      : !search && !disabled && !finished && !rejected ? "busy" : "";
    const recall = make("div", "recall-details");
    if (followup) recall.append(make("p", "memory-meta", followup.memory_included ? "Sent to model" : "No memory sent"));
    for (const lookup of searches) {
      if (searches.length > 1) {
        recall.append(make("h4", "score-label", lookup.context?.query ?? eventSummary(lookup)));
      }
      const excerpt = lookup.context?.selected_excerpt?.text;
      if (excerpt) recall.append(make("blockquote", "recall-excerpt", excerpt));
      if (!lookup.candidates?.length) continue;
      if (searches.length === 1) recall.append(make("h4", "score-label", "Cosine similarity · −1 to 1"));
      if (Number.isFinite(lookup.min_score)) {
        recall.append(make("p", "memory-meta", `Minimum similarity ${lookup.min_score}`));
      }
      for (const { id, reference, score } of lookup.candidates) {
        const row = make("div", "score-row");
        row.dataset.selected = String(id === lookup.selected || lookup.included?.includes(id) === true);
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

  const backgroundStatus = job?.event === "memory.extraction_started" ? "Consolidating"
    : job?.event === "memory.extraction_postponed" ? "Postponed"
    : job?.event === "memory.extraction_finished" ? "Saved" : "Idle";
  const backgroundValue = byId("status-background");
  backgroundValue.textContent = backgroundStatus;
  backgroundValue.dataset.state = job?.event === "memory.extraction_started" ? "busy" : "";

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
  const records = memory.records
    .filter((record) => [record.entities[0], record.text, record.id, record.spoken_at, record.event_date, record.event_time]
      .join(" ").toLowerCase().includes(search))
    .sort((a, b) => a.entities[0].localeCompare(b.entities[0]));
  const nodes = records.map((record) => {
    const entity = record.entities[0];
    const card = make("article", "memory-record");
    const heading = make("div", "memory-head");
    const remove = make("button", "pill follow memory-delete", "Delete");
    remove.type = "button";
    remove.disabled = deletingMemories.has(record.id);
    remove.setAttribute("aria-label", `Delete memory for ${entity}`);
    remove.addEventListener("click", () => deleteMemory(record.id, entity, remove));
    const edit = make("button", "pill follow memory-edit", "Edit");
    edit.type = "button";
    edit.disabled = remove.disabled;
    edit.setAttribute("aria-label", `Edit memory for ${entity}`);
    edit.addEventListener("click", () => openMemoryEditor(record));
    const actions = make("div", "memory-actions");
    actions.append(edit, remove);
    heading.append(make("h3", "memory-subject-title", entity), actions);
    card.append(heading, make("p", "memory-summary", record.text));
    return card;
  });
  if (!nodes.length) {
    nodes.push(make("p", "empty-state", search ? "No matching memories." : "No memories yet."));
  }
  byId("memory-list").replaceChildren(...nodes);
}

function openMemoryEditor(record) {
  editedMemory = record;
  byId("memory-editor-title").textContent = `Edit memory for ${record.entities[0]}`;
  byId("memory-edit-text").value = record.text;
  byId("memory-edit-status").hidden = true;
  memoryEditor.showModal();
  byId("memory-edit-text").focus();
}

byId("memory-edit-cancel").addEventListener("click", () => memoryEditor.close());
memoryEditor.addEventListener("cancel", (event) => {
  if (byId("memory-edit-save").disabled) event.preventDefault();
});
byId("memory-edit-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const record = editedMemory;
  const save = byId("memory-edit-save");
  if (!record || save.disabled) return;
  const input = byId("memory-edit-text");
  const cancel = byId("memory-edit-cancel");
  const feedback = byId("memory-edit-status");
  const text = input.value.trim();
  feedback.hidden = true;
  if (!text) {
    feedback.textContent = "Memory text cannot be empty.";
    feedback.hidden = false;
    input.focus();
    return;
  }
  save.disabled = cancel.disabled = input.disabled = true;
  try {
    const response = await fetch(`/api/memories/${record.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, original: record.text }),
    });
    const payload = await response.json();
    if (!response.ok) {
      if (response.status === 409 || response.status === 404) refreshMemory().catch(() => {});
      throw new Error(payload.error);
    }
    memoryRefresh += 1;
    memory.records = memory.records.map((item) => item.id === record.id ? payload.record : item);
    memoryEditor.close();
    const status = byId("memory-action-status");
    status.textContent = `Saved memory for ${record.entities[0]}.`;
    status.hidden = false;
    renderMemory();
  } catch (error) {
    feedback.textContent = error.message || "Unable to save the memory.";
    feedback.hidden = false;
  } finally {
    save.disabled = cancel.disabled = input.disabled = false;
  }
});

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
  const promptUnavailable = !connected || closed || savedPrompt === null || promptSaving;
  promptText.disabled = savedPrompt === null || promptSaving;
  promptSave.disabled = promptUnavailable || promptText.value === savedPrompt;
  promptRemove.disabled = promptUnavailable || !savedPrompt;
  byId("send").disabled = unavailable || promptSaving || !byId("message").value.trim();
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
    }
    if (typeof state.system_prompt === "string" && !promptSaving) {
      savedPrompt = state.system_prompt;
      if (!promptEdited) promptText.value = savedPrompt;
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
        event.event === "memory.extraction_finished")) {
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
async function saveSystemPrompt(prompt) {
  promptSaving = true;
  promptStatus.textContent = "";
  renderConnection();
  try {
    const response = await fetch("/api/system-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ system_prompt: prompt }),
      signal: AbortSignal.timeout(5000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    savedPrompt = result.system_prompt;
    promptText.value = savedPrompt;
    promptEdited = false;
    promptStatus.textContent = savedPrompt
      ? "Saved. Applies to the next message."
      : "Removed. Applies to the next message.";
  } catch (error) {
    promptStatus.textContent = error.message;
  } finally {
    promptSaving = false;
    renderConnection();
  }
}

promptText.addEventListener("input", () => {
  promptEdited = promptText.value !== savedPrompt;
  promptStatus.textContent = "";
  renderConnection();
});
promptForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!promptSave.disabled) saveSystemPrompt(promptText.value);
});
promptRemove.addEventListener("click", () => {
  if (!promptRemove.disabled) saveSystemPrompt("");
});

const defaultProfilePhoto = "/profile-cat.png";
let agentProfile = { display_name: "hippocampus", photo_base64: null };
let pendingPhoto = null;
let profileBusy = false;
let profileTrigger = null;
const profileEditor = byId("profile-editor");
const profileName = byId("profile-name");
const profileFile = byId("profile-file");
const profilePreview = byId("profile-preview");
const profileError = byId("profile-error");

function profilePhoto(photo) {
  return photo ? `data:image/png;base64,${photo}` : defaultProfilePhoto;
}

function addAgentProfile(message, meta) {
  const button = make("button", "profile-avatar");
  button.type = "button";
  button.title = "Edit profile";
  button.setAttribute("aria-label", "Edit profile");
  const image = make("img");
  image.alt = "";
  image.onerror = () => {
    if (image.getAttribute("src") !== defaultProfilePhoto) image.src = defaultProfilePhoto;
  };
  image.src = profilePhoto(agentProfile.photo_base64);
  button.append(image);
  button.addEventListener("click", async () => {
    await initialProfile;
    if (profileEditor.open) return;
    profileTrigger = button;
    profileName.value = agentProfile.display_name;
    setPendingPhoto(agentProfile.photo_base64);
    profileFile.value = "";
    showProfileError();
    profileEditor.showModal();
  });
  message.append(button);
  meta.append(make("span", "profile-display-name", agentProfile.display_name));
}

function applyAgentProfile(profile) {
  agentProfile = profile;
  document.querySelectorAll(".profile-avatar img").forEach((image) => {
    image.src = profilePhoto(profile.photo_base64);
  });
  document.querySelectorAll(".profile-display-name").forEach((name) => {
    name.textContent = profile.display_name;
  });
}

function setPendingPhoto(photo) {
  pendingPhoto = photo;
  profilePreview.src = profilePhoto(photo);
}

function showProfileError(message = "") {
  profileError.textContent = message;
  profileError.hidden = !message;
}

function setProfileBusy(busy) {
  profileBusy = busy;
  for (const id of ["profile-name", "profile-choose", "profile-reset", "profile-save", "profile-cancel"]) {
    byId(id).disabled = busy;
  }
}

async function chooseProfilePhoto() {
  const file = profileFile.files[0];
  profileFile.value = "";
  if (!file) return;
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type) || file.size > 5 * 1024 * 1024) {
    showProfileError("Choose a PNG, JPEG, or WebP photo up to 5 MiB.");
    return;
  }
  setProfileBusy(true);
  showProfileError();
  try {
    const image = await createImageBitmap(file);
    try {
      const side = Math.min(image.width, image.height);
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 256;
      canvas.getContext("2d").drawImage(
        image, (image.width - side) / 2, (image.height - side) / 2,
        side, side, 0, 0, 256, 256,
      );
      const encoded = canvas.toDataURL("image/png");
      if (!encoded.startsWith("data:image/png;base64,")) throw new Error();
      setPendingPhoto(encoded.split(",")[1]);
    } finally {
      image.close();
    }
  } catch {
    showProfileError("This photo could not be opened.");
  } finally {
    setProfileBusy(false);
  }
}

async function saveAgentProfile() {
  if (profileBusy) return;
  const name = profileName.value.trim();
  if (!name || [...name].length > 32) {
    showProfileError("Enter a display name of 1–32 characters.");
    profileName.focus();
    return;
  }
  setProfileBusy(true);
  showProfileError();
  try {
    const response = await fetch("/api/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: name, photo_base64: pendingPhoto }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    applyAgentProfile(result);
    profileEditor.close();
  } catch (error) {
    showProfileError(error.message || "Unable to save the profile.");
  } finally {
    setProfileBusy(false);
  }
}

byId("profile-choose").addEventListener("click", () => profileFile.click());
profileFile.addEventListener("change", chooseProfilePhoto);
byId("profile-reset").addEventListener("click", () => {
  setPendingPhoto(null);
  showProfileError();
});
byId("profile-cancel").addEventListener("click", () => profileEditor.close());
byId("profile-save").addEventListener("click", saveAgentProfile);
profileName.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) saveAgentProfile();
});
profileEditor.addEventListener("cancel", (event) => {
  if (profileBusy) event.preventDefault();
});
profileEditor.addEventListener("close", () => {
  if (profileTrigger?.isConnected) profileTrigger.focus();
  else document.querySelector(".profile-avatar:last-of-type")?.focus();
  profileTrigger = null;
});
const initialProfile = fetch("/api/profile", { signal: AbortSignal.timeout(5000) }).then(async (response) => {
  if (response.ok) applyAgentProfile(await response.json());
}).catch(() => {});

renderSelection();
poll();
