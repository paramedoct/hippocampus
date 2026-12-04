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

function renderResponse(node, text) {
  node.innerHTML = responseMarkdown.render(text);
}
