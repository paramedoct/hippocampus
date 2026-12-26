"use strict";

const byId = id => document.getElementById(id);
const query = document.querySelector("#query input");
const minimum = byId("minimum");
const settings = byId("settings-dialog");
const journal = byId("entries-dialog");
const day = new Intl.DateTimeFormat("ko-KR", {month:"long", day:"numeric", weekday:"short"});
const minute = new Intl.DateTimeFormat("ko-KR", {timeStyle:"short", hourCycle:"h23"});
const entries = count => Number.isFinite(count) ? `${count.toLocaleString()}건` : "–";
const journalDate = new Intl.DateTimeFormat("en-US", {month: "short", day: "2-digit"});
const clock = new Intl.DateTimeFormat("en-GB", {timeStyle: "medium"});
const stamp = new Intl.DateTimeFormat("ko-KR", {
  month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const duration = ms => Number.isFinite(ms) ? `${(ms / 1000).toFixed(1)}초` : "–";
let topics = [];
let compactions = [];
let oldest = false;
let lastContent;
let score;
let saving = false;

function connection(label, state) {
  const node = byId("connection");
  node.dataset.state = state;
  node.textContent = label;
  byId("alert").hidden = state !== "error";
  byId("alert").textContent = state === "error" ? label : "";
}

function monitor(data) {
  const work = data.processing;
  if (data.error) connection(data.error, "error");
  else connection("연결됨", "ready");

  renderHostMetrics(data.host_metrics);
  byId("model").textContent = displayModelName(data.model);
  byId("embedding-model").textContent = displayModelName(data.embedding_model);
  if (!saving) setScore(data.min_score);

  let task = "대기 중";
  if (data.error) task = "일시 중지";
  else if (work.topic_id) task = `요약 중 #${work.topic_id}`;
  else if (work.batch_entries) task = `처리 중 · ${entries(work.batch_entries)}`;
  byId("work").textContent = task;
  const queued = data.topics.filter(topic => topic.pending);
  const remaining = work.consolidation_remaining || queued.reduce((n, t) => n + t.pending_entries, 0);
  byId("pending").textContent = entries(remaining);
  byId("queue").textContent = `토픽 ${queued.length}개 · 로그 ${entries(remaining)}`;
}

function append(parent, tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  parent.append(element);
  return element;
}

for (const button of document.querySelectorAll(".close")) {
  button.onclick = () => button.closest("dialog").close();
}

function setScore(value) {
  score = value;
  byId("settings").disabled = !Number.isFinite(score);
  byId("current-score").textContent = String(score);
  byId("save").disabled = saving || minimum.valueAsNumber === score;
}

byId("settings").onclick = () => {
  minimum.value = score;
  byId("feedback").textContent = "";
  byId("save").disabled = true;
  settings.showModal();
  minimum.focus();
  minimum.select();
};
minimum.oninput = () => {
  byId("feedback").textContent = "";
  byId("save").disabled = minimum.valueAsNumber === score;
};
byId("threshold").onsubmit = async event => {
  event.preventDefault();
  if (saving || minimum.valueAsNumber === score) return;
  const value = minimum.valueAsNumber;
  saving = true;
  minimum.disabled = byId("save").disabled = true;
  byId("feedback").textContent = "저장 중…";
  try {
    const response = await fetch("/api/recall/settings", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({min_score: value}), signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) throw new Error();
    const result = await response.json();
    setScore(result.min_score);
    byId("feedback").textContent = "저장했습니다.";
  } catch {
    byId("feedback").textContent = "저장 결과를 확인할 수 없습니다.";
  } finally {
    saving = false;
    minimum.disabled = false;
    byId("save").disabled = minimum.valueAsNumber === score;
  }
};

async function entryPage(path, before) {
  const url = before ? `${path}?before=${before}` : path;
  const response = await fetch(url, {signal: AbortSignal.timeout(6500)});
  if (!response.ok) throw new Error();
  const page = await response.json();
  const lines = page.entries.reverse().map(entry => {
    const at = new Date(entry.timestamp / 1000);
    return `${journalDate.format(at)} ${clock.format(at)} ${entry.source}: ${entry.message || "(빈 메시지)"}`;
  });
  return {lines, before: page.before, total: page.total};
}

async function copyLogs(text, active) {
  if (navigator.clipboard) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      if (!active()) return;
    }
  }
  // The Clipboard API is unavailable over plain HTTP on the local network.
  const field = document.createElement("textarea");
  field.value = text;
  field.readOnly = true;
  journal.append(field);
  try {
    field.select();
    if (!document.execCommand("copy")) throw new Error();
  } finally {
    field.remove();
    byId("entries-content").focus({preventScroll: true});
  }
}

journal.onclick = event => {
  if (event.target !== journal) return;
  const box = journal.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) journal.close();
};

function showEntries(path, title) {
  journal.setAttribute("aria-label", title);
  const content = byId("entries-content");
  const status = byId("entries-status");
  const more = byId("entries-more");
  const copy = byId("entries-copy");
  const error = byId("copy-error");
  const records = document.createElement("ol");
  const active = () => journal.open && records.isConnected;
  content.replaceChildren(status, more, records);
  copy.classList.remove("copied");
  more.disabled = false;
  error.textContent = "";
  let before, total, feedbackTimer;
  async function load() {
    if (document.activeElement === more) content.focus({preventScroll: true});
    more.hidden = true;
    copy.disabled = true;
    status.textContent = "원본을 불러오는 중…";
    try {
      const page = await entryPage(path, before);
      if (!active()) return;
      total ??= page.total;
      const lines = document.createDocumentFragment();
      for (const line of page.lines) append(lines, "li", line);
      const newest = lines.lastElementChild;
      records.prepend(lines);
      before = page.before;
      status.textContent = "";
      if (!records.childElementCount) status.textContent = "보관된 원본이 없습니다.";
      else if (!before && records.childElementCount < total) status.textContent = "보관된 원본만 표시합니다.";
      more.textContent = "이전 기록 더 보기";
      more.hidden = !before;
      newest?.scrollIntoView({block: "end"});
    } catch {
      if (!active()) return;
      status.textContent = "원본을 불러오지 못했습니다.";
      more.textContent = "다시 시도";
      more.hidden = false;
    } finally {
      if (active()) copy.disabled = !records.childElementCount;
    }
  }
  copy.onclick = async () => {
    clearTimeout(feedbackTimer);
    copy.classList.remove("copied");
    copy.disabled = more.disabled = true;
    error.textContent = "";
    try {
      const chunks = [Array.from(records.children, item => item.textContent).join("\n")];
      let cursor = before;
      while (cursor) {
        const page = await entryPage(path, cursor);
        if (!active()) return;
        chunks.push(page.lines.join("\n"));
        cursor = page.before;
      }
      await copyLogs(chunks.reverse().join("\n"), active);
      if (active()) copy.classList.add("copied");
    } catch {
      if (active()) error.textContent = "로그를 복사하지 못했습니다.";
    } finally {
      if (active()) {
        copy.disabled = more.disabled = false;
        feedbackTimer = setTimeout(() => {
          if (!active()) return;
          copy.classList.remove("copied");
          error.textContent = "";
        }, 1500);
      }
    }
  };
  more.onclick = load;
  journal.showModal();
  load();
}

function rawButton(button, scope, id, count, title) {
  button.type = "button";
  button.classList.add("raw");
  button.textContent = entries(count);
  button.setAttribute("aria-haspopup", "dialog");
  button.setAttribute("aria-label", `${title} ${entries(count)} 보기`);
  button.title = "저널 원본 보기";
  button.onclick = () => showEntries(`/api/${scope}/${id}/entries`, title);
}

function row(topic, open) {
  const item = byId("row").content.firstElementChild.cloneNode(true);
  item.dataset.id = topic.id;
  item.open = open;
  const at = new Date(topic.updated / 1000);
  const time = item.querySelector("time");
  time.dateTime = at.toISOString();
  time.textContent = minute.format(at);
  const logs = item.querySelector(".logs");
  rawButton(logs, "topics", topic.id, topic.count, `토픽 #${topic.id} · 저널 원본`);
  const text = item.querySelector(".text");
  if (topic.pending) append(text, "span", `대기 ${entries(topic.pending_entries)}`).className = "pending";
  text.append(topic.summary || "첫 요약 대기 중");

  const extra = item.querySelector(".extra");
  const last = topic.last_compacted_at;
  const recent = last ? `최근 요약 ${new Date(last * 1000).toLocaleString("ko-KR")}` : "요약 이력 없음";
  const meta = append(extra, "p", `#${topic.id} · `);
  const source = append(meta, "button", "");
  rawButton(source, "topics", topic.id, topic.count, `토픽 #${topic.id} · 저널 원본`);
  source.prepend("저널 원본 ");
  meta.append(` · 요약 ${topic.compactions}회 · ${recent}`);
  if (topic.related.length) {
    append(extra, "h3", "유사 토픽");
    for (const match of topic.related.slice(0, 5)) {
      const other = topics.find(t => t.id === match.id);
      append(extra, "p", `#${match.id} · ${match.score.toFixed(4)}　${other?.summary || ""}`);
    }
  }
  for (const entry of compactions.filter(c => c.topic_id === topic.id)) {
    const heading = append(extra, "h3", `${stamp.format(entry.at * 1000)} · `);
    const source = append(heading, "button", "");
    rawButton(source, "compactions", entry.id, entry.input_count, `요약 #${entry.id} · 저널 원본`);
    source.prepend("원본 ");
    heading.append(` · ${duration(entry.duration_ms)}`);
    append(extra, "p", entry.summary);
  }
  return item;
}

function renderQueue() {
  const queue = byId("consolidation-queue");
  queue.replaceChildren();
  for (const topic of topics.filter(t => t.pending)) {
    const button = append(queue, "button", `#${topic.id} · 대기 ${entries(topic.pending_entries)} · ${topic.summary || "첫 요약 대기 중"}`);
    button.onclick = () => {
      if (!byId("query").hidden) search(false);
      const row = byId("feed").querySelector(`details[data-id="${topic.id}"]`);
      row.open = true;
      row.querySelector("summary").focus();
    };
  }
  queue.hidden = !queue.childElementCount;
}

function render() {
  const count = topics.reduce((sum, t) => sum + t.count, 0);
  byId("total").textContent = `토픽 ${topics.length}개 · 로그 ${count.toLocaleString()}건`;
  const term = query.value.trim().toLowerCase();
  const visible = topics.filter(t => `${t.summary} #${t.id} ${t.count}`.toLowerCase().includes(term));
  if (oldest) visible.reverse();
  const open = new Set(Array.from(document.querySelectorAll("details[open]"), item => item.dataset.id));
  const focus = document.activeElement.closest("details")?.dataset.id;
  const groups = new Map();
  let focused;
  for (const topic of visible) {
    const date = new Date(topic.updated / 1000);
    const label = date.getFullYear() === new Date().getFullYear()
      ? day.format(date) : `${date.getFullYear()}년 ${day.format(date)}`;
    if (!groups.has(label)) {
      const group = document.createElement("div");
      group.className = "group";
      if (groups.size) append(group, "h2", label);
      groups.set(label, group);
    }
    const item = row(topic, open.has(String(topic.id)));
    groups.get(label).append(item);
    if (item.dataset.id === focus) focused = item;
  }
  const label = groups.keys().next().value || "";
  const weekday = label.indexOf("(");
  byId("day").textContent = weekday < 0 ? label : label.slice(0, weekday);
  if (weekday >= 0) append(byId("day"), "span", label.slice(weekday));
  byId("feed").replaceChildren(...groups.values());
  focused?.querySelector("summary").focus({preventScroll: true});
  byId("status").hidden = visible.length > 0;
  byId("status").textContent = term ? "검색 결과가 없습니다." : "수집된 로그가 없습니다.";
}

async function refresh() {
  try {
    const response = await fetch("/api/topics", {signal: AbortSignal.timeout(6500)});
    if (!response.ok) throw new Error();
    const data = await response.json();
    monitor(data);
    const content = JSON.stringify([data.topics, data.compactions]);
    if (content !== lastContent) {
      topics = data.topics;
      compactions = data.compactions;
      renderQueue();
      render();
      lastContent = content;
    }
  } catch {
    for (const value of document.querySelectorAll("dd, .vitals b")) value.textContent = "–";
    connection("연결 끊김", "error");
  } finally {
    setTimeout(refresh, 3000);
  }
}

byId("monitor").onclick = () => {
  const metrics = byId("metrics");
  metrics.hidden = !metrics.hidden;
  byId("monitor").setAttribute("aria-expanded", String(!metrics.hidden));
};
byId("sort").onclick = () => {
  oldest = !oldest;
  byId("sort").querySelector("span").textContent = oldest ? "오래된순" : "최신순";
  byId("sort").classList.toggle("reverse", oldest);
  render();
};
function search(active) {
  byId("tools").hidden = active;
  byId("query").hidden = !active;
  byId("search").setAttribute("aria-expanded", active);
  if (active) query.focus();
  else {
    query.value = "";
    render();
    byId("search").focus();
  }
}
byId("search").onclick = () => search(true);
document.querySelector("#query button").onclick = () => search(false);
query.oninput = render;
query.onkeydown = event => { if (event.key === "Escape") search(false); };
refresh();
