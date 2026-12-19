"use strict";

const responseMarkdown = window.markdownit({ html: false, breaks: true }).disable("image");

function formatMath(source, display) {
  try {
    return window.katex.renderToString(source.trim(), {
      displayMode: display,
      output: "mathml",
      trust: false,
      maxExpand: 100,
      maxSize: 10,
    });
  } catch {
    const escape = responseMarkdown.utils.escapeHtml;
    return escape(display ? `\\[${source}\\]` : `\\(${source}\\)`);
  }
}

responseMarkdown.block.ruler.before("paragraph", "display_math", (state, start, end, silent) => {
  const first = state.src.slice(state.bMarks[start] + state.tShift[start], state.eMarks[start]);
  const open = first.startsWith("\\[") ? "\\[" : first.startsWith("$$") ? "$$" : null;
  if (!open) return false;

  const close = open === "$$" ? "$$" : "\\]";
  const lines = [];
  let heading = null;
  for (let line = start; line < end; line += 1) {
    const text = line === start ? first.slice(open.length)
      : state.src.slice(state.bMarks[line], state.eMarks[line]);
    if (line === start && /^#{1,6}\s+\S/.test(text.trim())) {
      heading = text.trim();
      continue;
    }
    const closing = text.trimEnd();
    if (!closing.endsWith(close)) {
      lines.push(text);
      continue;
    }
    lines.push(closing.slice(0, -close.length));
    if (!lines.join("").trim()) return false;
    if (silent) return true;

    // Some model responses put a Markdown title immediately after the opening delimiter.
    if (heading) state.md.block.parse(heading, state.md, state.env, state.tokens);
    const token = state.push("display_math", "div", 0);
    token.block = true;
    token.content = lines.join("\n");
    state.line = line + 1;
    return true;
  }
  return false;
}, { alt: ["paragraph"] });

responseMarkdown.inline.ruler.before("escape", "inline_math", (state, silent) => {
  const source = state.src.slice(state.pos, state.posMax);
  const match = /^(?:\\\(([^\n]+?)\\\)|\$(?![\s$])((?:\\.|[^\\$\n])+?)(?<!\s)\$(?![\d$]))/.exec(source);
  if (!match) return false;
  if (!silent) state.push("inline_math", "math", 0).content = match[1] ?? match[2];
  state.pos += match[0].length;
  return true;
});

responseMarkdown.renderer.rules.inline_math = (tokens, index) => formatMath(tokens[index].content, false);
responseMarkdown.renderer.rules.display_math = (tokens, index) =>
  `<div class="math-display">${formatMath(tokens[index].content, true)}</div>\n`;

// Only repair the last inline block for display. The actual reply stays untouched.
function previewInline(token, env) {
  const text = token.content.trimEnd();
  const tail = token.children.at(-1);
  if (tail?.type === "text") {
    // Never make a partially received destination clickable.
    tail.content = tail.content.replace(/(?<!\\)\[([^\]\n]+)\]\([^()\s]*$/, "$1");
    if (tail.content.trim().length > 2) {
      tail.content = tail.content.replace(/\s+(?:\*{1,2}|__?|~~?|`{1,2})$/, "");
    }
  }
  const literal = token.children.filter(child => child.type === "text")
    .map(child => child.content).join(" ");
  const markers = text.matchAll(/(?<!\\)(\*\*|__|~~|`+|\*|_)(?=\S)/g);
  const opener = Array.from(markers).findLast(match => literal.includes(match[0]) ||
    (match[0].length === 2 && text.endsWith(match[0][0]) && literal.includes(match[0][0])));
  if (!opener) return;
  const marker = opener[0];
  const body = text.slice(opener.index + marker.length);
  if (!body || body.includes(marker)) return;
  const partial = marker.length === 2 && body.endsWith(marker[0]);
  const suffix = partial ? marker[0] : marker;
  const children = [];
  responseMarkdown.inline.parse(text + suffix, responseMarkdown, env, children);
  const last = children.findLast(child => child.type !== "text" || child.content);
  if (last?.markup === marker && (last.nesting === -1 || last.type === "code_inline")) {
    token.children = children;
  }
}

function renderResponse(node, text, draft = false) {
  const env = {};
  const tokens = responseMarkdown.parse(text, env);
  if (draft) {
    const last = tokens.findLast(token => token.type === "inline" || token.type === "fence" ||
      token.type === "code_block" || token.type === "display_math");
    if (last?.type === "inline") previewInline(last, env);
  }
  node.innerHTML = responseMarkdown.renderer.render(tokens, responseMarkdown.options, env);
}
