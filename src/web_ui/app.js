"use strict";

const byId = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const turns = new Map();
const background = [];
let memory = { profile: {}, records: [] };
let cursor = 0;
let session = null;
let selection = null;
let follow = true;
let view = "turn";
let busy = null;
let sending = false;
let connected = false;
let closed = false;
let draftMessage = null;

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function duration(ms) {
  if (!Number.isFinite(ms)) return "—";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function showDuration(id, ms) {
  const metric = byId(id);
  if (!Number.isFinite(ms)) {
    metric.textContent = "—";
    return;
  }
  const [value, unit] = duration(ms).split(" ");
  metric.replaceChildren(document.createTextNode(value), make("span", "metric-unit", ` ${unit}`));
}

function updateTranscript(update, forceScroll = false) {
  const transcript = byId("transcript");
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
  if (event.scope === "background") {
    background.push(event);
    if (background.length > 30) background.shift();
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

function renderResponseTime(events) {
  const completed = events.find((event) => event.event === "turn.finished");
  const latest = selection !== null && selection === [...turns.keys()].at(-1);
  showDuration("time-total", completed?.elapsed_ms ?? (latest ? busy : null));
}

function renderMetrics(events) {
  renderResponseTime(events);
  const calls = events.filter((event) => event.event === "ollama.response" && event.endpoint === "/api/chat");
  const sum = (key) => {
    const values = calls.map((row) => row[key]).filter(Number.isFinite);
    return values.length ? values.reduce((total, value) => total + value, 0) : null;
  };
  showDuration("time-prefill", sum("prefill_ms"));
  showDuration("time-decode", sum("decode_ms"));
  const cached = sum("cached_tokens");
  const tokens = sum("prompt_tokens");
  return cached === null ? null : `${cached} / ${tokens ?? "?"} tokens cached`;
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
    case "memory.lookup": return `${event.mode} · ${event.found ? "found" : "missing"} · ${duration(event.elapsed_ms)}`;
    case "memory.skipped": return event.reason.replaceAll("_", " ");
    case "memory.disabled": return "Memory disabled";
    case "episode.started": return `Reviewing turns ${event.batch_turn_ids.join(", ")}`;
    case "episode.finished": return `${event.action} · ${event.kind || "event"} · ${duration(event.elapsed_ms)}`;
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

function activityRow(label, value, kind) {
  const row = make("div", "activity-row");
  row.dataset.kind = kind;
  row.append(make("dt", "", label), make("dd", "", value));
  return row;
}

function renderTurn(events, cache) {
  const nodes = [];
  const context = events.find((event) => event.event === "context.selected");
  const tool = events.find((event) => event.event === "tool.requested");
  const rejected = events.some((event) => event.event === "tool.rejected");
  const search = events.find((event) => event.event === "memory.search");
  const lookup = events.find((event) => event.event === "memory.lookup");
  const followup = events.find((event) => event.event === "tool.followup");
  const disabled = events.some((event) => event.event === "memory.disabled");
  const finished = events.some((event) => event.event === "turn.finished");
  if (context) {
    const list = make("dl", "activity");
    const history = `${context.messages} prior ${context.messages === 1 ? "message" : "messages"}${context.dropped_messages ? ` · ${context.dropped_messages} dropped` : ""}`;
    const toolStatus = tool ? `${tool.tool.replaceAll("_", " ")}${rejected ? " · rejected" : ""}`
      : finished || events.some((event) => event.event === "tool.none") ? "No call" : "—";
    const memoryStatus = search?.selected != null ? `Selected #${search.selected}`
      : followup?.memory_included || lookup?.found ? "Recalled"
      : search || lookup ? "No match"
      : disabled ? "Off" : finished ? "Unused" : "—";
    list.append(
      activityRow("Context", cache ? `${history} · ${cache}` : history, "context"),
      activityRow("Tool", toolStatus, "tool"),
      activityRow("Memory", memoryStatus, "memory"),
    );
    nodes.push(list);
  } else {
    nodes.push(make("p", "inspector-empty", "Turn details appear after you send a message."));
  }
  const jobs = background.filter((event) => event.event.startsWith("episode.")).slice(-6).reverse();
  if (events.length) {
    const log = make("div", "event-log");
    log.append(...events.map(card));
    nodes.push(expandable(`Trace · ${events.length}`, `trace-${selection}`, log));
  }
  if (jobs.length) {
    const log = make("div", "event-log");
    log.append(...jobs.map(card));
    nodes.push(expandable("Background activity", "background", log));
  }
  replacePanel(byId("view-turn"), nodes);
}

function renderContext(events) {
  const requests = events.filter((event) => event.event === "ollama.request" && event.endpoint === "/api/chat" && event.context?.request);
  const nodes = [];
  requests.forEach((event, index) => {
    const request = event.context.request;
    const group = make("div");
    for (const message of request.messages || []) {
      const line = make("div", "context-line");
      const title = message.tool_name ? `${message.role} · ${message.tool_name}` : message.role;
      line.append(make("div", "context-role", title), make("p", "", message.content || "Tool call"));
      group.append(line);
    }
    group.append(rawDetail("Raw JSON", `request-${selection}-${index}`, request));
    const count = request.messages.length;
    nodes.push(expandable(`Request ${index + 1} · ${count} ${count === 1 ? "message" : "messages"}`, `context-${selection}-${index}`, group));
  });
  if (!requests.length) nodes.push(make("p", "inspector-empty", "No Ollama chat request for this turn."));
  replacePanel(byId("view-context"), nodes);
}

function renderTools(events) {
  const actions = events.filter((event) =>
    (event.event.startsWith("tool.") || event.event.startsWith("memory."))
    && !["tool.none", "memory.skipped"].includes(event.event));
  const nodes = [];
  actions.forEach((event, index) => {
    nodes.push(card(event));
    if (event.context) nodes.push(rawDetail("Details", `tool-${selection}-${index}`, event.context));
  });
  if (!nodes.length) nodes.push(make("p", "inspector-empty", "No tool or memory activity for this turn."));
  replacePanel(byId("view-tools"), nodes);
}

function renderMemory() {
  const search = byId("memory-filter").value.trim().toLowerCase();
  const fits = (...values) => values.join(" ").toLowerCase().includes(search);
  const profile = Object.entries(memory.profile).filter(([key, value]) => fits(key, key.replaceAll("_", " "), value));
  const records = memory.records.filter((item) => fits(item.text, item.kind, item.speaker, item.id));
  const nodes = [make("h3", "section-title", `Profile · ${profile.length}`)];
  for (const [key, value] of profile) {
    const item = make("article", "memory-record");
    item.append(make("div", "memory-title", key.replaceAll("_", " ")), make("p", "memory-text", value));
    nodes.push(item);
  }
  if (!profile.length) nodes.push(make("p", "inspector-empty", "No matching profile facts."));
  nodes.push(make("h3", "section-title", `Stored excerpts · ${records.length}`));
  for (const record of records) {
    const item = make("article", "memory-record");
    const heading = make("div", "memory-head");
    const label = record.kind === "legacy" ? "Legacy · excluded from search" : record.kind;
    const time = new Date(record.spoken_at);
    heading.append(
      make("span", "memory-title", `#${record.id} · ${label}`),
      make("span", "memory-meta", Number.isNaN(time.getTime()) ? record.spoken_at : time.toLocaleString()),
    );
    item.append(heading, make("p", "memory-text", record.text));
    nodes.push(item);
  }
  if (!records.length) nodes.push(make("p", "inspector-empty", "No matching excerpts."));
  byId("memory-list").replaceChildren(...nodes);
}

async function refreshMemory() {
  const response = await fetch("/api/memories");
  if (!response.ok) {
    byId("memory-list").replaceChildren(make("p", "inspector-empty", "Unable to read stored memories."));
    return;
  }
  memory = await response.json();
  renderMemory();
}

function renderSelection() {
  const events = turns.get(selection) || [];
  byId("selection").textContent = selection === null ? "" : `#${selection}`;
  byId("follow").setAttribute("aria-pressed", String(follow));
  for (const button of document.querySelectorAll(".turn-link")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.turn) === selection));
  }
  const cache = renderMetrics(events);
  if (view === "turn") renderTurn(events, cache);
  if (view === "context") renderContext(events);
  if (view === "tools") renderTools(events);
}

function selectTab(name, focus = false) {
  view = name;
  document.querySelector(".inspection-content").scrollTop = 0;
  for (const tab of tabs) {
    const active = tab.id === `tab-${name}`;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !active;
    if (active && focus) tab.focus();
  }
  renderSelection();
  if (name === "memory") refreshMemory().catch(() => {
    byId("memory-list").replaceChildren(make("p", "inspector-empty", "Unable to read stored memories."));
  });
}

function renderConnection() {
  const indicator = byId("connection");
  indicator.dataset.state = !connected || closed ? "error" : busy !== null ? "busy" : "ready";
  indicator.querySelector("span").textContent = !connected ? "Disconnected" : closed ? "Stopped" : busy !== null ? "Generating" : "Ready";
  byId("send").disabled = sending || !connected || closed || busy !== null || !byId("message").value.trim();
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
      if (view === "memory" && state.events.some((event) => ["episode.finished", "turn.finished"].includes(event.event))) {
        refreshMemory().catch(() => {});
      }
    } else {
      renderResponseTime(turns.get(selection) || []);
    }
  } catch (error) {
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
    if (!(event.key in offsets)) return;
    event.preventDefault();
    selectTab(tabs[(index + offsets[event.key] + tabs.length) % tabs.length].id.slice(4), true);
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
byId("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = byId("message");
  const message = input.value.trim();
  if (!message || byId("send").disabled) return;
  sending = true;
  showError();
  renderConnection();
  try {
    const response = await fetch("/api/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || "Unable to send the message.");
    if (input.value.trim() === message) input.value = "";
    busy = 0;
    input.focus();
  } catch (error) {
    showError(error.message);
  } finally {
    sending = false;
    renderConnection();
  }
});
renderSelection();
poll();
