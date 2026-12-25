"use strict";

const byId = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const turns = new Map();
const dialogue = byId("dialogue");
let memory = { records: [] };
const deletingMemories = new Set();
const memoryEditor = byId("memory-editor");
let editedMemory = null;
let memoryRefresh = 0;
let memoryLoaded = false;
let cursor = 0;
let session = null;
let selection = null;
let view = "chat";

let busy = null;
let sending = false;
let connected = false;
let closed = false;
let lastDraft = "";
const memorySources = new Map();
let consolidation = null;
let consolidationEvent = null;
let consolidationQueueKey = "";
let consolidationControlBusy = false;
let recallPreviewTimer = null;
let recallPreviewSequence = 0;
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

const clientStorageKey = "hippocampus-browser-client";
const clientId = sessionStorage.getItem(clientStorageKey)
  || (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`);
sessionStorage.setItem(clientStorageKey, clientId);

function releaseBrowserClient() {
  const body = new Blob(
    [JSON.stringify({ client_id: clientId, connected: false })],
    { type: "application/json" },
  );
  navigator.sendBeacon("/api/presence", body);
}

window.addEventListener("pagehide", releaseBrowserClient);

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

const transcript = byId("transcript");
const waiting = byId("waiting");
let requestSequence = 0;
let awaitingReply = false;
let conversationStarted = false;

function setConversationStarted(started) {
  conversationStarted = started;
  byId("view-chat").classList.toggle("conversation-started", started);
}

function beginWait() {
  lastDraft = "";
  setConversationStarted(true);
  awaitingReply = true;
  dialogue.hidden = true;
  pager.hidden = true;
  waiting.hidden = false;
}

function endWait(restore) {
  if (waiting.hidden) return;
  waiting.hidden = true;
  dialogue.hidden = false;
  if (restore) layoutDialogue();
}

const pager = byId("pages");
const previousPage = byId("previous-page");
const nextPage = byId("next-page");
const expanded = byId("expanded-reply");
const source = document.createElement("div");
const measure = document.createElement("div");
measure.inert = true;
transcript.parentElement.append(measure);
let pages = [];
let pageIndex = 0;
let visiblePage = null;

// Keep math and table rows intact. Each boundary points into the rendered tree.
function dialogueUnits(root) {
  const units = [];
  function visit(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      for (const match of node.data.matchAll(/\S+[^\S\n]*\n?|\s/g)) {
        units.push({ node, start: match.index, text: match[0] });
      }
    } else if (node.matches("math, .math-display, tr, br, hr") || !node.childNodes.length) {
      units.push({ node, text: node.textContent || "\n" });
    } else {
      node.childNodes.forEach(visit);
    }
  }
  root.childNodes.forEach(visit);
  return units;
}

function dialogueSlice(first, last) {
  const range = document.createRange();
  if (first.start === undefined) range.setStartBefore(first.node);
  else range.setStart(first.node, first.start);
  if (last.start === undefined) range.setEndAfter(last.node);
  else range.setEnd(last.node, last.start + last.text.length);
  let fragment = range.cloneContents();
  // A range wholly inside a link or list does not include its outer markup.
  let parent = range.commonAncestorContainer;
  if (parent.nodeType === Node.TEXT_NODE) parent = parent.parentNode;
  while (parent !== source) {
    const wrapper = parent.cloneNode(false);
    wrapper.append(fragment);
    fragment = wrapper;
    parent = parent.parentNode;
  }
  return fragment;
}

let readingOffset = 0;

function layoutDialogue(append = false) {
  if (!transcript.clientHeight || dialogue.hidden) return;
  const style = getComputedStyle(transcript);
  const height = transcript.getBoundingClientRect().bottom - parseFloat(style.paddingBottom)
    - dialogue.getBoundingClientRect().top;
  measure.className = "bubble story-text measure";
  measure.style.width = dialogue.getBoundingClientRect().width + "px";
  let units = dialogueUnits(source);
  let start = 0;
  let offset = 0;
  // Closing markup can change earlier nodes. Reuse only identical complete pages.
  if (append) {
    let count = 0;
    for (const page of pages.slice(0, -1)) {
      if (page.end >= units.length || !page.content.isEqualNode(
        dialogueSlice(units[start], units[page.end - 1]))) break;
      start = page.end;
      offset += page.content.textContent.length;
      count++;
    }
    pages.length = count;
  } else pages = [];
  while (start < units.length) {
    const fits = end => {
      measure.replaceChildren(dialogueSlice(units[start], units[end - 1]));
      return measure.getBoundingClientRect().height <= height + .5 && measure.scrollWidth <= measure.clientWidth;
    };
    // Bound the search locally even when the remaining response is very long.
    let end = start;
    let high = start + 1;
    while (high <= units.length && fits(high)) {
      end = high;
      high = start + 2 * (end - start);
    }
    high = Math.min(high, units.length + 1);
    while (high - end > 1) {
      const mid = Math.floor((end + high) / 2);
      if (fits(mid)) end = mid;
      else high = mid;
    }
    const unit = units[start];
    const oversized = end === start;
    if (oversized && unit.start !== undefined && unit.text.length > 1) {
      const segments = new Intl.Segmenter(undefined, { granularity: "grapheme" });
      const parts = Array.from(segments.segment(unit.text), ({ segment, index }) =>
        ({ node: unit.node, start: unit.start + index, text: segment }));
      if (parts.length > 1) {
        units = units.slice(0, start).concat(parts, units.slice(start + 1));
        continue;
      }
    }
    if (oversized) {
      end++;
      // Include formatting whitespace after an atomic block on the same page.
      while (end < units.length && units[end].start !== undefined && !units[end].text.trim()) end++;
    }
    if (end < units.length && !oversized) {
      let length = 0;
      let boundary = start;
      let sentence = 0;
      for (let i = start; i < end; i++) {
        length += units[i].text.length;
        if (/[.!?。！？]\s*$|\n$/.test(units[i].text)) {
          boundary = i + 1;
          sentence = length;
        }
      }
      if (sentence >= length * .55) end = boundary;
    }
    const content = dialogueSlice(unit, units[end - 1]);
    pages.push({ content, offset, oversized, end });
    offset += content.textContent.length;
    start = end;
  }
  measure.replaceChildren();
  goToPage(Math.max(0, pages.findLastIndex(page => page.offset <= readingOffset)));
}

new ResizeObserver(() => layoutDialogue()).observe(transcript);
document.fonts.ready.then(() => layoutDialogue());

function closestOffset(text, sample, offset) {
  if (!sample) return offset;
  let closest = -1;
  for (let i = text.indexOf(sample); i >= 0; i = text.indexOf(sample, i + 1)) {
    if (closest < 0 || Math.abs(i - offset) < Math.abs(closest - offset)) closest = i;
    if (i >= offset) break;
  }
  return closest < 0 ? offset : closest;
}

function goToPage(index) {
  if (index < 0 || index >= Math.max(1, pages.length)) return;
  pageIndex = index;
  const page = pages[index];
  readingOffset = page?.offset ?? 0;
  pager.hidden = pages.length < 2;
  previousPage.disabled = index === 0;
  nextPage.disabled = index + 1 >= pages.length;
  byId("page-count").textContent = (index + 1) + " / " + pages.length;
  dialogue.classList.toggle("more", !nextPage.disabled);
  if (page && page === visiblePage) return;
  visiblePage = page;
  dialogue.replaceChildren();
  if (page?.oversized) {
    const open = make("button", "", "확대해서 보기");
    open.onclick = () => {
      expanded.querySelector(".bubble").replaceChildren(page.content.cloneNode(true));
      expanded.showModal();
    };
    dialogue.append(open);
  } else if (page) dialogue.append(page.content.cloneNode(true));
}

previousPage.onclick = () => goToPage(pageIndex - 1);
nextPage.onclick = () => goToPage(pageIndex + 1);
dialogue.addEventListener("click", event => {
  if (!event.target.closest("a, button") && !getSelection().toString()) nextPage.click();
});
transcript.addEventListener("keydown", event => {
  if (pager.hidden || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  goToPage(pageIndex + (event.key === "ArrowLeft" ? -1 : 1));
});

function setDialogue(text, draft, limited, preserve) {
  const offset = preserve ? readingOffset : 0;
  const sample = preserve && offset ? source.textContent.slice(offset, offset + 24) : "";
  const append = preserve && text.startsWith(lastDraft);
  source.replaceChildren();
  if (text) {
    renderResponse(source, text, draft);
    for (const list of source.querySelectorAll("ol")) {
      let number = list.start;
      for (const item of list.children) item.value = number++;
    }
  }
  if (limited) source.append(make("span", "limit", "Output limit reached"));
  readingOffset = closestOffset(source.textContent, sample, offset);
  if (!append) pages = [];
  layoutDialogue(append);
}

function renderDraft(text) {
  if (!text.trim() || text === lastDraft) return;
  awaitingReply = false;
  endWait(false);
  setDialogue(text, true, false, Boolean(lastDraft));
  lastDraft = text;
}

function showReply(text, limited = false) {
  awaitingReply = false;
  endWait(false);
  setDialogue(text, false, limited, Boolean(lastDraft) && Boolean(text));
  lastDraft = "";
}

function showError(text = "") {
  const area = byId("chat-error");
  area.hidden = !text;
  area.textContent = text;
}

function consume(event) {
  if (event.event === "context.reset") {
    setConversationStarted(false);
    showReply("");
    turns.clear();
    selection = null;
  }
  if (event.scope === "background") {
    consumeConsolidation(event);
  }
  if (event.event === "context.restored") {
    const latest = event.context?.history?.findLast(message => message.role === "assistant");
    setConversationStarted(Boolean(latest?.content));
    lastDraft = "";
    showReply(latest?.content || "");
  }
  if (!Number.isInteger(event.turn)) return;
  if (!turns.has(event.turn)) turns.set(event.turn, []);
  turns.get(event.turn).push(event);
  if (event.event === "context.selected") {
    selection = event.turn;
  } else if (event.event === "turn.finished") {
    showReply(event.context?.reply || "", event.output_limit_reached);
  }
}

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

function inputCount(count, unit) {
  return `${count} ${unit}${count === 1 ? "" : "s"}`;
}

function compactionInputs(conversation) {
  const inputs = make("div", "compaction-inputs");
  const context = make("details", "compaction-context");
  const recall = make("details", "compaction-recall");
  let count = 0;
  conversation.forEach((turn, index) => {
    const label = `Turn ${index + 1}`;
    context.append(promptMessage(`${label} · User`, turn.user));
    if (turn.assistant != null) context.append(promptMessage("Assistant", turn.assistant));
    for (const message of turn.recalled_context || []) {
      recall.append(promptMessage(`${label} · ${message.role}`, message.content));
      count++;
    }
  });
  context.prepend(make("summary", "", `Context · ${inputCount(conversation.length, "turn")}`));
  recall.prepend(make("summary", "", `Recall · ${inputCount(count, "message")}`));
  inputs.append(context, make("span", "", "+"), count ? recall : make("div", "compaction-recall", "Recall · None"));
  return inputs;
}

function startConsolidation(event) {
  const { turn_id: id, context } = event;
  const conversation = context?.conversation || [];
  const log = byId("consolidation-log");
  const article = make("article", "consolidation-job");
  article.dataset.turnId = String(id);
  const header = make("header", "consolidation-header");
  const title = make("h3");
  title.append(`#${id} · `, consolidationTime(conversation[0]?.spoken_at ?? event.at));
  const status = make("span", "consolidation-status", "Compacting");
  status.setAttribute("role", "status");
  status.dataset.state = "running";
  header.append(title, status);
  const output = make("p", "compaction-output");
  const details = make("details", "consolidation-details");
  details.append(make("summary", "consolidation-details-summary", "Prompt sequence details"));
  const sequence = make("div", "prompt-sequence");
  details.append(sequence);
  article.append(header, compactionInputs(conversation), output, details);
  byId("consolidation-empty").hidden = true;
  log.prepend(article);
  while (log.children.length > 16) log.lastElementChild.remove();
  return { id, status, sequence, output, conversation };
}

function promptMessage(role, content) {
  const item = make("div", "prompt-sequence-message");
  item.append(make("span", "prompt-sequence-role", role || "message"));
  const value = typeof content === "string" ? content : JSON.stringify(content, null, 2);
  item.append(make("pre", "prompt-sequence-text", value ?? ""));
  return item;
}

function promptEventDetails(event) {
  const context = event.context || {};
  const body = make("div", "prompt-sequence-body");
  if (event.event === "ollama.request") {
    const request = context.request || {};
    for (const message of Array.isArray(request.messages) ? request.messages : []) {
      body.append(promptMessage(message.role, message.content));
    }
    if (request.input != null) body.append(promptMessage("embedding input", request.input));
    const options = { ...request };
    delete options.messages;
    delete options.input;
    if (Object.keys(options).length) {
      body.append(rawDetail("Request options and tools", `prompt-options-${event.at}`, options));
    }
  } else if (event.event === "ollama.response" && context.message?.content != null) {
    body.append(promptMessage("model response", context.message.content));
  } else if (Object.keys(context).length) {
    body.append(rawDetail("Event context", `prompt-context-${event.at}`, context));
  }
  return body;
}

function promptSequenceEvent(event) {
  const entry = card(event);
  entry.classList.add("prompt-sequence-event");
  entry.dataset.event = event.event;
  const meta = [event.scope, event.turn == null ? "" : `turn ${event.turn}`, event.at]
    .filter(Boolean).join(" · ");
  if (meta) entry.append(make("p", "memory-meta", meta));
  const details = promptEventDetails(event);
  if (details.childElementCount) entry.append(details);
  return entry;
}

function removeConsolidation(id) {
  const log = byId("consolidation-log");
  for (const article of [...log.children]) {
    if (article.dataset.turnId === String(id)) article.remove();
  }
  if (consolidation?.id === id) consolidation = null;
  byId("consolidation-empty").hidden = log.childElementCount > 0;
}

function consumeConsolidation(event) {
  if (event.event.startsWith("memory.extraction_")) consolidationEvent = event;
  if (event.event === "memory.extraction_discarded") {
    removeConsolidation(event.turn_id);
    return;
  }
  if (event.event === "memory.extraction_started") {
    if (consolidation?.id === event.turn_id) {
      consolidation.status.textContent = "Compacting";
      consolidation.output.textContent = "";
      consolidation.status.dataset.state = "running";
    } else {
      consolidation = startConsolidation(event);
    }
  }
  if (!consolidation) return;
  if (event.event === "memory.consolidation_stage" && event.stage === "summary") {
    if (event.status === "complete") {
      consolidation.output.textContent = event.context?.text || "No summary generated.";
      consolidation.status.textContent = "Finalizing";
    } else if (event.status === "error") {
      consolidation.output.textContent = event.context?.error || "Compaction failed.";
    }
  }
  consolidation.sequence.append(promptSequenceEvent(event));
  if (event.event === "memory.extraction_finished" && event.turn_id === consolidation.id) {
    consolidation.status.textContent = event.changes ? "Saved" : "No changes";
    consolidation.status.dataset.state = "complete";
    const conversation = consolidation.conversation;
    const saved = (event.context?.saved || []).filter(edit => edit.action !== "remove");
    for (const edit of saved) {
      memorySources.set(edit.id, {
        title: conversation[0]?.user?.slice(0, 64),
        preview: conversation.at(-1)?.user?.slice(0, 240),
        turns: conversation.length,
        recall_messages: conversation.reduce((n, turn) => n + (turn.recalled_context?.length || 0), 0),
      });
    }
    if (selectedJob?.id === event.turn_id && saved.length) {
      pendingRecordId = saved[0].id;
    }
    consolidation = null;
  } else if (event.event === "memory.extraction_postponed" && event.turn_id === consolidation.id) {
    consolidation.status.textContent = event.held ? "On hold" : "Failed";
    consolidation.status.dataset.state = "error";
    consolidation.output.textContent = event.error_type;
    consolidation = null;
  }
}

const queueLabels = { collecting: "Current chat", queued: "Waiting", requested: "Queued", processing: "Compacting", held: "On hold" };
const runButton = byId("consolidation-run");
const discardButton = byId("consolidation-discard");
const queuePanel = byId("consolidation-queue");
const memoryDetail = byId("memory-detail");
const recordActions = byId("record-actions");
const editButton = recordActions.querySelector(".memory-edit");
const deleteButton = recordActions.querySelector(".memory-delete");
let queueJobs = [];
let visibleJobs = [];
let pendingRecordId = null;
let selectedJob = null;
let selectedRecord = null;
let visibleRecords = [];

byId("recent-runs").addEventListener("click", () => byId("runs-dialog").showModal());
runButton.addEventListener("click", () =>
  controlConsolidation(selectedJob.status === "held" ? "retry" : "run", selectedJob));
discardButton.addEventListener("click", () => controlConsolidation("discard", selectedJob));

editButton.addEventListener("click", () => openMemoryEditor(selectedRecord));
deleteButton.addEventListener("click", () => deleteMemory(selectedRecord.id));

function updateRecordActions() {
  recordActions.hidden = !selectedRecord;
  editButton.disabled = deleteButton.disabled = deletingMemories.has(selectedRecord?.id);
}

function updateQueueActions() {
  const state = selectedJob?.status;
  const label = state === "held" ? "Retry" : "Run now";
  byId("queue-actions").hidden = !selectedJob;
  runButton.querySelector("span").textContent = label;
  runButton.disabled = consolidationControlBusy || !["collecting", "queued", "held"].includes(state);
  discardButton.disabled = consolidationControlBusy || !selectedJob;
}

async function controlConsolidation(action, job) {
  if (consolidationControlBusy || !job) return;
  const { id } = job;
  if (action === "discard" && !window.confirm(
    `Discard conversation #${id} from the queue? Chat history will be preserved.\n\n${job.preview}`
  )) return;
  consolidationControlBusy = true;
  updateQueueActions();
  const status = byId("consolidation-control-status");
  status.textContent = "Updating queue…";
  try {
    const turns = job.status === "collecting" ? job.turns : undefined;
    const response = await fetch("/api/consolidation", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, id, turns }), signal: AbortSignal.timeout(5000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Unable to update queue.");
    if (action === "discard") removeConsolidation(id);
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    consolidationControlBusy = false;
    updateQueueActions();
  }
}

function queueCounts(job) {
  return `${inputCount(job.turns, "turn")} · ${job.recall_messages} recalled`;
}

function memoryBadge(job) {
  const badge = make("span", "memory-badge", queueLabels[job.status]);
  badge.dataset.state = job.status;
  return badge;
}

function renderConsolidationQueue(queue = []) {
  const key = JSON.stringify(queue);
  if (key === consolidationQueueKey) return;
  consolidationQueueKey = key;
  queueJobs = queue;
  renderQueue();
}

function renderQueue() {
  const query = memorySearch.value.trim().toLowerCase();
  const jobs = queueJobs.filter(job =>
    `${job.title} ${job.preview} ${queueLabels[job.status]} #${job.id}`.toLowerCase().includes(query));
  if (memoryOrder.getAttribute("aria-pressed") !== "true") jobs.reverse();
  visibleJobs = jobs;
  byId("queue-count").textContent = jobs.length;
  queuePanel.replaceChildren(...jobs.map(job => {
    const row = make("button", "queue-row");
    row.type = "button";
    row.dataset.id = job.id;
    const date = new Date(job.spoken_at);
    const time = make("time", "", Number.isFinite(date.getTime()) ? memoryClock.format(date) : "—");
    time.dateTime = job.spoken_at;
    const info = make("span", "queue-info");
    info.append(make("span", "queue-preview", job.title || `Conversation #${job.id}`),
      make("span", "memory-meta", queueCounts(job)));
    row.append(time, info, memoryBadge(job));
    row.addEventListener("click", () => inspectMemory(job, null));
    return row;
  }));
  if (!jobs.length) queuePanel.append(make("p", "empty-state", query ? "No matching conversations." : "Queue is empty."));
  selectMemory(jobs.find(item => item.id === selectedJob?.id), selectedRecord);
}

const memoryDialog = byId("memory-dialog");
const inspector = memoryDetail.closest(".inspector");
const workspace = inspector.parentElement;
const compactView = window.matchMedia("(max-width: 760px)");
byId("close-memory").addEventListener("click", () => memoryDialog.close());
memoryDialog.addEventListener("close", () => workspace.append(inspector));
compactView.addEventListener("change", () => memoryDialog.close());

function inspectMemory(job, record) {
  pendingRecordId = null;
  byId("memory-action-status").hidden = true;
  selectMemory(job, record);
  if (compactView.matches) {
    memoryDialog.append(inspector);
    memoryDialog.showModal();
  }
}

function selectMemory(job, record) {
  selectedJob = job || null;
  selectedRecord = record || null;
  if (!selectedJob && !selectedRecord) {
    selectedJob = visibleJobs[0];
    if (!selectedJob) selectedRecord = visibleRecords[0];
  }
  for (const row of queuePanel.querySelectorAll(".queue-row")) {
    row.setAttribute("aria-pressed", String(row.dataset.id === String(selectedJob?.id)));
  }
  const list = byId("memory-list");
  list.querySelector(".selected")?.classList.remove("selected");
  if (selectedRecord) {
    list.querySelector(`[data-id="${selectedRecord.id}"]`)?.classList.add("selected");
  }
  updateQueueActions();
  updateRecordActions();
  renderMemoryDetail();
}

function renderMemoryDetail() {
  const content = byId("memory-content");
  const record = selectedRecord;
  const job = selectedJob;
  const item = job || record;
  content.replaceChildren();
  content.scrollTop = 0;
  if (!item) {
    content.append(make("p", "empty-state", "No items to display."));
    return;
  }
  const meta = record ? recordActions.querySelector(".memory-meta") : make("p", "memory-meta");
  const date = new Date(item.spoken_at ?? NaN);
  meta.textContent = `#${item.id}`;
  if (Number.isFinite(date.getTime())) {
    const time = make("time", "", `${memoryDate.format(date)} · ${memoryClock.format(date)}`);
    time.dateTime = item.spoken_at;
    meta.append(" · ", time);
  }
  if (record) {
    const body = make("div", "memory-summary");
    renderResponse(body, record.text);
    content.append(body);
    const source = memorySources.get(record.id);
    if (source?.preview) {
      const details = make("details", "memory-source");
      details.append(make("summary", "", `Conversation · ${queueCounts(source)}`));
      if (source.title && source.title !== source.preview) {
        details.append(make("p", "source-preview", source.title));
      }
      details.append(make("p", "source-preview", `“${source.preview}”`));
      content.append(details);
    }
    return;
  }

  const header = make("div", "memory-heading");
  const heading = job.title && job.title !== job.preview ? job.title : "Conversation";
  header.append(make("h3", "queue-preview", heading), memoryBadge(job));
  content.append(header, meta);
  if (job.preview) content.append(make("p", "source-preview", `“${job.preview}”`));
  const workflow = make("ol", "memory-workflow");
  const summary = { collecting: "Ready to run", held: "On hold", processing: "Generating…", queued: "Ready to run", requested: "Queued" };
  const steps = [
    ["Conversation", queueCounts(job)],
    ["Summary", summary[job.status]],
    ["Saved memory", "Pending"],
  ];
  for (const [label, value] of steps) {
    const step = make("li", "", label);
    step.append(make("span", "memory-meta", value));
    workflow.append(step);
  }
  content.append(workflow);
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
    case "memory.recall": return event.decision;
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
      if (lookup.context?.passages) {
        recall.append(make("p", "memory-meta", lookup.context.query),
          make("p", "memory-meta", "Sent · " + (lookup.included.map(id => "#" + id).join(", ") || "—")));
      }
      if (lookup.context?.literal) {
        const ids = list => list.map(id => "#" + id).join(", ") || "—";
        recall.append(make("p", "memory-meta", lookup.context.query),
          make("p", "memory-meta", `Text · ${ids(lookup.context.literal)} · Semantic · ${ids(lookup.context.semantic)}`),
          make("p", "memory-meta", `Sent · ${ids(lookup.included)} · ${lookup.bytes_used} bytes`));
      }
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
        const label = reference ? `#${id} · ${reference}` : `#${id}`;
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

  const backgroundStatus = job?.event === "memory.extraction_started" ? "Compacting"
    : job?.event === "memory.extraction_postponed" ? (job.held ? "On hold" : "Postponed")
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

const memorySearch = byId("memory-search");
const memoryOrder = byId("memory-order");
const memoryDate = new Intl.DateTimeFormat("en-US", { dateStyle: "medium" });
const memoryClock = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const narrowSearch = window.matchMedia("(max-width: 480px), (min-width: 761px) and (max-width: 900px)");
function updateSearchHint() {
  memorySearch.placeholder = narrowSearch.matches ? "Search…" : "Search queue and memories…";
}
narrowSearch.addEventListener("change", updateSearchHint);
updateSearchHint();

function filterMemory() {
  byId("view-memory").scrollTop = 0;
  renderQueue();
  renderMemory();
}

memorySearch.addEventListener("input", filterMemory);
memoryOrder.addEventListener("click", () => {
  const ascending = memoryOrder.getAttribute("aria-pressed") !== "true";
  memoryOrder.setAttribute("aria-pressed", String(ascending));
  memoryOrder.title = ascending ? "Oldest first · Show newest first" : "Newest first · Show oldest first";
  filterMemory();
});

function renderMemory() {
  if (!memoryLoaded) return;
  const query = memorySearch.value.trim().toLowerCase();
  const direction = memoryOrder.getAttribute("aria-pressed") === "true" ? 1 : -1;
  const rows = memory.records
    .filter(record => record.text.toLowerCase().includes(query))
    .map(record => ({ record, date: new Date(record.spoken_at ?? NaN) }));
  rows.sort((a, b) => {
    if (!Number.isFinite(a.date.getTime())) return Number.isFinite(b.date.getTime()) ? 1 : 0;
    if (!Number.isFinite(b.date.getTime())) return -1;
    return direction * (a.date - b.date);
  });

  const list = byId("memory-list");
  visibleRecords = rows.map(row => row.record);
  const current = visibleRecords.find(record => record.id === selectedRecord?.id);
  if (!rows.length) {
    selectMemory(selectedJob, null);
    const message = query ? "No matching passages." : "No memory passage yet.";
    list.replaceChildren(make("p", "empty-state", message));
    return;
  }
  const groups = new Map();
  for (const { record, date } of rows) {
    const valid = Number.isFinite(date.getTime());
    const day = valid ? memoryDate.format(date) : "Unknown date";
    if (!groups.has(day)) {
      const group = make("section", "memory-day");
      group.append(make("h3", "", day));
      groups.set(day, group);
    }
    const time = valid ? make("time", "", memoryClock.format(date)) : make("span", "", "—");
    if (valid) time.dateTime = record.spoken_at;
    groups.get(day).append(memoryCard(record, time));
  }
  list.replaceChildren(...groups.values());
  selectMemory(selectedJob, current);
}

function memoryCard(record, time) {
  const card = make("article", "memory-record");
  card.dataset.id = record.id;
  card.tabIndex = 0;
  card.addEventListener("click", event => {
    if (!event.target.closest("button, a")) inspectMemory(null, record);
  });
  card.addEventListener("keydown", event => {
    if (event.target === card && ["Enter", " "].includes(event.key)) {
      event.preventDefault();
      inspectMemory(null, record);
    }
  });
  const body = make("div", "memory-summary");
  renderResponse(body, record.text);
  card.append(time, body);
  return card;
}

function openMemoryEditor(record) {
  editedMemory = record;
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
      if (response.status === 409 || response.status === 404) refreshMemory();
      throw new Error(payload.error);
    }
    memoryRefresh += 1;
    memory.records = memory.records.map((item) => item.id === record.id ? payload.record : item);
    memoryEditor.close();
    const status = byId("memory-action-status");
    status.textContent = "Memory passage saved.";
    status.hidden = false;
    renderMemory();
    if (selectedRecord?.id !== record.id) memoryDialog.close();
  } catch (error) {
    feedback.textContent = error.message || "Unable to save the memory.";
    feedback.hidden = false;
  } finally {
    save.disabled = cancel.disabled = input.disabled = false;
  }
});

async function refreshMemory() {
  const request = ++memoryRefresh;
  const snapshot = await fetch("/api/memories")
    .then(response => response.ok ? response.json() : null)
    .catch(() => null);
  if (request !== memoryRefresh) return;
  memoryLoaded = Array.isArray(snapshot?.records);
  if (!memoryLoaded) {
    visibleRecords = [];
    selectMemory(selectedJob, null);
    byId("memory-list").replaceChildren(make("p", "empty-state", "Unable to read the memory."));
    return;
  }
  memory = snapshot;
  if (pendingRecordId != null) {
    selectedRecord = memory.records.find(item => item.id === pendingRecordId);
    selectedJob = null;
    pendingRecordId = null;
  }
  renderMemory();
}

async function deleteMemory(id) {
  if (deletingMemories.has(id) || !window.confirm("Delete this passage?")) return;
  deletingMemories.add(id);
  updateRecordActions();
  const status = byId("memory-action-status");
  status.hidden = false;
  status.textContent = "Deleting the memory…";
  try {
    const response = await fetch(`/api/memories/${id}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) {
      throw new Error((await response.json()).error);
    }
    memoryRefresh += 1;
    memory.records = memory.records.filter((record) => record.id !== id);
    if (selectedRecord?.id === id) memoryDialog.close();
    status.textContent = response.ok ? "Memory passage deleted." : "Memory passage was already removed.";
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
  renderMetrics(events);
  renderTurn(events);
}

function selectTab(name, focus = false) {
  if (view === name) return;
  view = name;
  byId("chat-detail").hidden = name !== "chat";
  memoryDetail.hidden = name !== "memory";
  byId("memory-tools").hidden = name !== "memory";
  if (name === "chat") memoryDialog.close();
  for (const tab of tabs) {
    const active = tab.id === `tab-${name}`;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !active;
    if (active && focus) tab.focus();
  }
  if (name === "chat") {
    resizeMessage();
    layoutDialogue();
  }
  if (name === "memory") refreshMemory();
}

function renderConnection() {
  const indicator = byId("connection");
  indicator.dataset.state = !connected || closed ? "error" : busy !== null ? "busy" : "ready";
  indicator.querySelector("span").textContent = !connected ? "Disconnected" : closed ? "Stopped" : busy !== null ? "Generating" : "Ready";
  const unavailable = awaitingReply || sending || !connected || closed || busy !== null;
  byId("new-conversation").disabled = unavailable;
  tuning.querySelector("button").disabled = unavailable || tuningSaving;
  const promptUnavailable = !connected || closed || savedPrompt === null || promptSaving;
  promptText.disabled = savedPrompt === null || promptSaving;
  promptSave.disabled = promptUnavailable || promptText.value === savedPrompt;
  promptRemove.disabled = promptUnavailable || !savedPrompt;
  byId("send").setAttribute("aria-busy", String(sending || busy !== null));
  byId("send").disabled = unavailable || promptSaving || !byId("message").value.trim();
}

function renderGauge(id, level, text) {
  const row = byId(id);
  const meter = row.querySelector("meter");
  if (Number.isFinite(level)) {
    meter.value = level;
    row.querySelector("span").textContent = text;
  } else {
    meter.removeAttribute("value");
    row.querySelector("span").textContent = "-";
  }
}

function renderHostMetrics(metrics) {
  const gib = bytes => (bytes / 2 ** 30).toFixed(1);
  const { ram_used_bytes: used, ram_total_bytes: total } = metrics || {};
  const valid = Number.isFinite(used) && Number.isFinite(total) && total > 0;
  renderGauge("host-ram", valid ? 100 * used / total : null,
    valid ? `${gib(used)} / ${gib(total)} GiB` : "-");
  for (const [id, value] of [["host-temp", metrics?.cpu_temp_c], ["host-pmic", metrics?.pmic_temp_c]]) {
    renderGauge(id, value, Number.isFinite(value) ? `${value.toFixed(1)} °C` : "-");
  }
}

function displayModelName(name) {
  if (!name) return "-";
  if (!/^hf\.co\//i.test(name)) return name;
  return name.split("/").at(-1)
    .replace(/[:-](?:I?Q\d[\w-]*|BF16|F16|F32)$/i, "")
    .replace(/[-.]GGUF$/i, "")
    .replace(/-(\d+(?:\.\d+)?[BM])$/i, ":$1")
    .replace(/([a-z])-(\d+(?:\.\d+)*)(?=:|$)/i, "$1$2");
}

async function poll() {
  const sequence = requestSequence;
  try {
    const response = await fetch(
      `/api/state?after=${cursor}&client_id=${encodeURIComponent(clientId)}`,
      { signal: AbortSignal.timeout(5000) },
    );
    if (!response.ok) throw new Error("Inspector disconnected.");
    const state = await response.json();
    if (sequence !== requestSequence) return;
    connected = true;
    closed = state.closed;
    busy = state.busy_ms;
    byId("model").textContent = displayModelName(state.model);
    byId("embedding-model").textContent = displayModelName(state.embedding_model);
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
    renderConsolidationQueue(state.consolidation_queue);
    const finished = state.events.some(event =>
      event.event === "turn.finished" || event.event === "context.reset");
    if (!finished || busy !== null) renderDraft(state.draft || "");
    if (state.error || closed) {
      awaitingReply = false;
      endWait(true);
    } else if (awaitingReply && busy !== null && waiting.hidden) {
      beginWait();
    }
    if (state.events.length) {
      renderSelection();
      if (view === "memory" && state.events.some((event) =>
        event.event === "memory.extraction_finished")) {
        refreshMemory();
      }
    } else {
      renderMetrics(turns.get(selection) || []);
    }
  } catch (error) {
    if (sequence !== requestSequence) return;
    endWait(true);
    renderHostMetrics(null);
    console.warn("Unable to update live chat state", error);
    connected = false;
  } finally {
    renderConnection();
    window.setTimeout(poll, busy !== null ? 150 : 850);
  }
}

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
function resizeMessage() {
  const field = byId("message");
  if (!field.clientWidth) return;
  field.style.height = "auto";
  const borders = field.offsetHeight - field.clientHeight;
  field.style.height = `${field.scrollHeight + borders}px`;
}

byId("message").addEventListener("input", () => {
  resizeMessage();
  renderConnection();
  scheduleRecallPreview();
});

function scheduleRecallPreview() {
  window.clearTimeout(recallPreviewTimer);
  const query = byId("message").value.trim();
  const panel = byId("recall-preview");
  const status = byId("recall-preview-status");
  const sequence = ++recallPreviewSequence;
  if (query.length < 3) {
    panel.hidden = true;
    byId("recall-preview-results").replaceChildren();
    return;
  }
  panel.hidden = false;
  status.textContent = "Searching…";
  recallPreviewTimer = window.setTimeout(async () => {
    try {
      const response = await fetch("/api/recall/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
        signal: AbortSignal.timeout(10000),
      });
      const result = await response.json();
      if (sequence !== recallPreviewSequence || byId("message").value.trim() !== query) return;
      if (!response.ok) throw new Error(result.error || "Search unavailable");
      const candidates = result.candidates || [];
      status.textContent = candidates.some(item => item.matched) ? "Similarity" : "No match above threshold";
      const rows = candidates.map(item => {
        const row = make("div", "recall-preview-row");
        row.append(make("span", "recall-preview-text", item.text));
        row.append(make("span", item.matched ? "recall-preview-score matched" : "recall-preview-score", item.score.toFixed(3)));
        return row;
      });
      if (!rows.length) rows.push(make("p", "memory-meta", "No saved memories yet."));
      byId("recall-preview-results").replaceChildren(...rows);
    } catch (error) {
      if (sequence !== recallPreviewSequence) return;
      status.textContent = error.message;
    }
  }, 350);
}
window.addEventListener("resize", resizeMessage);
resizeMessage();
byId("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!byId("send").disabled) byId("composer").requestSubmit();
  }
});
async function submitChatAction(path, payload) {
  const input = byId("message");
  requestSequence++;
  sending = true;
  if (payload.message) {
    beginWait();
  }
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
    if (!payload.message || input.value.trim() === payload.message) {
      input.value = "";
      scheduleRecallPreview();
      resizeMessage();
    }
    if (!payload.message || awaitingReply) busy = 0;
    input.focus();
  } catch (error) {
    awaitingReply = false;
    endWait(true);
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

const displayName = byId("display-name");
const chooseArt = byId("choose-art");
const landscape = byId("landscape");
const profileEditor = byId("profile-editor");
const profileName = byId("profile-name");
const profileFile = byId("profile-file");
const profileError = byId("profile-error");
const artError = byId("art-error");

function setIllustration(photo) {
  if (!photo) return;
  landscape.src = "data:image/png;base64," + photo;
  landscape.hidden = false;
  byId("sky").hidden = true;
}

async function loadProfile() {
  chooseArt.disabled = true;
  try {
    const response = await fetch("/api/profile", { signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("Unable to load the profile.");
    const profile = await response.json();
    displayName.textContent = profile.display_name;
    setIllustration(profile.photo_base64);
  } catch (error) {
    artError.textContent = error.message;
    artError.hidden = false;
  } finally {
    chooseArt.disabled = displayName.disabled = false;
  }
}

async function saveProfile(changes) {
  const response = await fetch("/api/profile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(changes),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

async function encodeIllustration(file) {
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type) || file.size > 20 * 1024 * 1024) {
    throw new Error("Choose a PNG, JPEG, or WebP image up to 20 MiB.");
  }
  const image = await createImageBitmap(file);
  try {
    const scale = Math.min(1, 1600 / image.width, 900 / image.height);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const photo = canvas.toDataURL("image/png").split(",")[1];
    if (!photo) throw new Error("Unable to convert the illustration.");
    return photo;
  } finally {
    image.close();
  }
}

chooseArt.addEventListener("click", () => profileFile.click());
profileFile.addEventListener("change", async () => {
  const file = profileFile.files[0];
  if (!file) return;
  profileFile.value = "";
  chooseArt.disabled = true;
  artError.hidden = true;
  try {
    const photo = await encodeIllustration(file);
    await saveProfile({ photo_base64: photo });
    setIllustration(photo);
  } catch (error) {
    artError.textContent = error.message;
    artError.hidden = false;
  } finally {
    chooseArt.disabled = false;
  }
});

displayName.addEventListener("click", () => {
  profileName.value = displayName.textContent;
  profileError.hidden = true;
  profileEditor.showModal();
  profileName.select();
});

async function saveName() {
  if (profileName.disabled) return;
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
    const result = await saveProfile({ display_name: name });
    displayName.textContent = result.display_name;
    profileEditor.close();
  } catch (error) {
    profileError.textContent = error.message;
    profileError.hidden = false;
  } finally {
    controls.forEach(control => control.disabled = false);
  }
}

byId("profile-cancel").addEventListener("click", () => profileEditor.close());
byId("profile-save").addEventListener("click", saveName);
profileName.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.isComposing) saveName();
});
profileEditor.addEventListener("cancel", event => {
  if (profileName.disabled) event.preventDefault();
});

loadProfile();
renderSelection();
poll();
