"""Dependency-free chat interface; Markdown is rendered into DOM nodes, never through innerHTML."""

EXAMPLES = (
    "How many papers are in the collection?",
    "Which papers discuss EEG?",
    "Which works are most cited within the collection?",
    "Which papers are most similar to the paper on Granger causality?",
)

HTML = (
    """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoGraph · Bibliographic assistant</title><link rel="stylesheet" href="/ui.css"></head>
<body>
<header><div class="brand"><span class="logo" aria-hidden="true">AG</span><div><h1>AutoGraph</h1>
<p id="scope">Loading collection...</p></div></div>
<button id="reset" type="button" title="Start a new conversation">New chat</button></header>
<nav class="tabs" aria-label="Sections"><button id="tab-chat" type="button" aria-selected="true">Chat</button>
<button id="tab-graph" type="button" aria-selected="false">Graph explorer</button></nav>
<main id="scroller"><section id="conversation" aria-live="polite">
<div id="welcome"><h2>Explore your paper collection</h2>
<p>Ask natural-language questions about papers acquired from arXiv and the works they cite:
find articles by topic, discover similar papers, and explore citations and references.</p>
<div id="examples">"""
    + "".join(f'<button type="button" class="example">{question}</button>' for question in EXAMPLES)
    + """</div></div></section></main>
<section id="graph-view" hidden aria-label="Graph explorer">
<form id="graph-form" class="graph-controls">
<label>Search <input id="graph-query" maxlength="200" placeholder="Title, author or tag"></label>
<label>Type <select id="graph-kind"><option value="all">All</option><option value="selected">Selected</option>
<option value="external">External</option><option value="unresolved">Unresolved</option></select></label>
<label>k <input id="graph-k" type="number" min="1" max="5" value="1" required></label>
<details class="graph-k-help"><summary aria-label="Information about k">i</summary>
<p>In the similarity view, each paper with an embedding selects up to k other visible papers
with embeddings, ordered by cosine similarity. An edge appears if either paper selects the other:
with k=1, a paper can have more than one edge because other papers can also select it.
There is no minimum similarity threshold: an edge does not imply a citation or necessarily
mean that the papers are very similar. Papers without embeddings remain visible but have no
similarity edges.</p></details>
<button type="submit">Show</button><button type="button" id="graph-next" hidden>Next page</button>
</form><div class="graph-controls">
<label>Relation <select id="graph-relation"><option value="similarity" selected>Similarity</option>
<option value="citation">Citations</option><option value="tag">Shared tags</option></select></label>
<span><b class="legend-selected">●</b> selected · <b class="legend-external">●</b> external ·
<b class="legend-unresolved">●</b> unresolved</span>
</div>
<p id="graph-status" role="status">Open the explorer to load the graph.</p>
<div class="graph-layout"><canvas id="graph-canvas" aria-label="Interactive graph"></canvas>
<aside id="graph-detail"><h3>Explore papers</h3><p>Select a node in the graph or list.</p>
<details open><summary>Node list</summary><div id="graph-list"></div></details></aside></div>
</section>
<footer id="chat-footer"><form id="chat"><label for="question" class="sr-only">Question about the collection</label>
<textarea id="question" required maxlength="8000" rows="1" placeholder="Ask about the collection..."></textarea>
<button id="send" type="submit" aria-label="Send"><svg viewBox="0 0 24 24" aria-hidden="true">
<path d="M3 20.5 21 12 3 3.5 3 10l12 2-12 2z"/></svg></button></form>
<p class="disclaimer">Answers may contain errors: verify cited papers. Read-only access.
Conversations are logged in MLflow.</p>
</footer><script src="/ui.js" defer></script></body></html>"""
)

CSS = r""":root{--bg:#0f141b;--panel:#161d27;--line:#263142;--text:#e6edf5;--muted:#8fa1b6;--accent:#4f8cff;
--user:#2b3a52;--code:#0b1017;color-scheme:dark}
@media (prefers-color-scheme:light){:root{--bg:#f7f8fa;--panel:#fff;--line:#e2e6ec;--text:#18202b;
--muted:#5f6c7b;--accent:#2f6fec;--user:#e8eefc;--code:#f1f3f6;color-scheme:light}}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;display:flex;flex-direction:column;background:var(--bg);color:var(--text);
font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.75rem 1.25rem;
border-bottom:1px solid var(--line);background:var(--panel)}
.brand{display:flex;align-items:center;gap:.75rem}.brand h1{font-size:1.05rem;margin:0}
.logo{display:grid;place-items:center;width:2.1rem;height:2.1rem;border-radius:50%;background:var(--accent);
color:#fff;font-weight:700;font-size:.8rem;flex:none}
#scope{margin:0;color:var(--muted);font-size:.78rem}
header button{background:transparent;color:var(--text);border:1px solid var(--line);border-radius:999px;
padding:.4rem .9rem;cursor:pointer}header button:hover{border-color:var(--accent)}
main{flex:1;overflow-y:auto}#conversation{max-width:52rem;margin:0 auto;padding:1.5rem 1.25rem 2rem}
#welcome{text-align:center;padding:8vh 0 0}#welcome h2{font-size:1.6rem;margin:0 0 .5rem}
#welcome p{color:var(--muted);max-width:36rem;margin:0 auto 1.5rem}
#examples{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;text-align:left}
@media (max-width:640px){#examples{grid-template-columns:1fr}}
.example{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:12px;
padding:.75rem 1rem;cursor:pointer;font:inherit;text-align:left}.example:hover{border-color:var(--accent)}
.msg{display:flex;gap:.75rem;margin:0 0 1.5rem}.msg.user{justify-content:flex-end}
.msg.user .body{background:var(--user);border-radius:18px 18px 4px 18px;padding:.6rem 1rem;max-width:80%;
white-space:pre-wrap;overflow-wrap:anywhere}
.msg.assistant .body{flex:1;min-width:0;overflow-wrap:anywhere}
.msg.assistant .logo{width:1.9rem;height:1.9rem;font-size:.7rem;margin-top:.1rem}
.body>:first-child{margin-top:0}.body>:last-child{margin-bottom:0}
.body p{margin:.4rem 0 .8rem}.body ul,.body ol{margin:.4rem 0 .8rem;padding-left:1.4rem}
.body li{margin:.25rem 0}.body h3,.body h4{margin:1rem 0 .4rem;font-size:1rem}
.body code{background:var(--code);border:1px solid var(--line);border-radius:5px;padding:0 .3rem;font-size:.88em}
.body pre{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:.75rem;overflow-x:auto}
.body pre code{border:0;padding:0;background:none}
.body blockquote{margin:.5rem 0;padding-left:.8rem;border-left:3px solid var(--line);color:var(--muted)}
.body table{border-collapse:collapse;margin:.5rem 0 .9rem;display:block;overflow-x:auto}
.body th,.body td{border:1px solid var(--line);padding:.35rem .6rem;text-align:left;vertical-align:top}
.body th{background:var(--panel)}.body a{color:var(--accent)}
.body hr{border:0;border-top:1px solid var(--line);margin:1rem 0}
.msg.error .body{color:#ff8a8a}
details{margin-top:.6rem;font-size:.8rem;color:var(--muted)}summary{cursor:pointer}
details pre{white-space:pre-wrap;max-height:22rem;overflow:auto;background:var(--code);padding:.6rem;
border-radius:8px;border:1px solid var(--line)}
.body.typing span{display:inline-block;width:.45rem;height:.45rem;margin-right:.25rem;border-radius:50%;
background:var(--muted);animation:blink 1.2s infinite both}.body.typing span:nth-child(2){animation-delay:.2s}
.body.typing span:nth-child(3){animation-delay:.4s}@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
footer{padding:.5rem 1.25rem 1rem}
#chat{max-width:52rem;margin:0 auto;display:flex;align-items:flex-end;gap:.5rem;background:var(--panel);
border:1px solid var(--line);border-radius:24px;padding:.45rem .45rem .45rem 1rem}
#chat:focus-within{border-color:var(--accent)}
#question{flex:1;resize:none;border:0;outline:0;background:transparent;color:inherit;font:inherit;
max-height:12rem;padding:.4rem 0}
#send{flex:none;width:2.4rem;height:2.4rem;border-radius:50%;border:0;background:var(--accent);cursor:pointer;
display:grid;place-items:center}#send svg{width:1.1rem;height:1.1rem;fill:#fff}
#send:disabled{opacity:.4;cursor:default}
.disclaimer{text-align:center;color:var(--muted);font-size:.72rem;margin:.5rem 0 0}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
[hidden]{display:none!important}.tabs{display:flex;gap:.5rem;padding:.4rem 1.25rem;border-bottom:1px solid var(--line)}
.tabs button,.graph-controls button{background:var(--panel);color:var(--text);border:1px solid var(--line);
border-radius:8px;padding:.4rem .8rem;cursor:pointer}.tabs button[aria-selected=true]{border-color:var(--accent)}
#graph-view{flex:1;min-height:0;display:flex;flex-direction:column;padding:.8rem 1.25rem;gap:.6rem}
.graph-controls{display:flex;gap:.7rem;align-items:center;flex-wrap:wrap}
.graph-controls input,.graph-controls select{background:var(--panel);color:var(--text);border:1px solid var(--line);
border-radius:6px;padding:.35rem}.graph-controls input[type=number]{width:4.2rem}
.graph-k-help{position:relative;margin:0;font-size:inherit;color:var(--text)}
.graph-k-help summary{display:grid;place-items:center;width:1.3rem;height:1.3rem;border:1px solid var(--muted);
border-radius:50%;font-size:.8rem;font-weight:700;list-style:none}
.graph-k-help summary::-webkit-details-marker{display:none}
.graph-k-help p{position:absolute;z-index:2;top:100%;left:0;width:min(22rem,80vw);margin:.4rem 0 0;
padding:.7rem;background:var(--panel);border:1px solid var(--line);border-radius:8px;
box-shadow:0 4px 16px #0004;white-space:normal}
.graph-controls label{white-space:nowrap}#graph-status{color:var(--muted);font-size:.82rem;margin:0}
.graph-layout{display:flex;gap:.75rem;flex:1;min-height:0}
#graph-canvas{flex:1;min-width:0;min-height:220px;border:1px solid var(--line);border-radius:10px;
background:var(--panel);touch-action:none;cursor:grab}
#graph-detail{width:20rem;max-width:40%;overflow:auto;background:var(--panel);border:1px solid var(--line);
border-radius:10px;padding:.8rem;overflow-wrap:anywhere}#graph-detail h3{margin-top:0}
#graph-detail a{color:var(--accent)}#graph-list{max-height:12rem;overflow:auto}
#graph-list button{display:block;width:100%;text-align:left;background:none;color:var(--text);
border:0;padding:.3rem;cursor:pointer}#graph-list button:hover{color:var(--accent)}
.legend-selected{color:#4f8cff}.legend-external{color:#49bd9c}.legend-unresolved{color:#d99b69}
.legend-citation{color:#a5b4c5}.legend-tag{color:#e6b866}.legend-similarity{color:#9279e7}
@media(max-width:700px){.graph-layout{flex-direction:column}#graph-detail{width:auto;max-width:none;max-height:35%}}"""

JS = r"""'use strict';
const history = [];
const conversation = document.querySelector('#conversation');
const scroller = document.querySelector('#scroller');
const input = document.querySelector('#question');
const send = document.querySelector('#send');
const reset = document.querySelector('#reset');
const welcome = document.querySelector('#welcome');
let busy = false;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Inline Markdown: code, bold, italic, links. Only text nodes and whitelisted elements are created.
const INLINE = /(`[^`]+`)|(\*\*[^*]+\*\*|__[^_]+__)|(\*[^*\s][^*]*\*|(?<!\w)_[^_\s][^_]*_(?!\w))|(\[[^\]]+\]\([^)\s]+\))|(https?:\/\/[^\s)]+)/;
function inline(text, parent) {
  while (text) {
    const match = INLINE.exec(text);
    if (!match) { parent.append(text); return; }
    if (match.index) parent.append(text.slice(0, match.index));
    const token = match[0];
    if (match[1]) parent.append(el('code', '', token.slice(1, -1)));
    else if (match[2]) inline(token.slice(2, -2), parent.appendChild(el('strong')));
    else if (match[3]) inline(token.slice(1, -1), parent.appendChild(el('em')));
    else {
      const parts = match[4] ? /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(token) : [token, token, token];
      if (/^https?:\/\//i.test(parts[2])) {
        const link = el('a'); link.href = parts[2]; link.target = '_blank'; link.rel = 'noopener noreferrer';
        inline(parts[1], link); parent.append(link);
      } else parent.append(parts[1]);
    }
    text = text.slice(match.index + token.length);
  }
}

const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const TABLE_RULE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
function cells(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim());
}
function markdown(source, parent) {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (/^\s*```/.test(line)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      parent.appendChild(el('pre')).append(el('code', '', code.join('\n')));
      continue;
    }
    const heading = /^\s*(#{1,6})\s+(.*)$/.exec(line);
    if (heading) { inline(heading[2], parent.appendChild(el(heading[1].length <= 2 ? 'h3' : 'h4'))); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { parent.append(el('hr')); i++; continue; }
    if (line.includes('|') && i + 1 < lines.length && TABLE_RULE.test(lines[i + 1])) {
      const table = parent.appendChild(el('table'));
      const head = table.appendChild(el('thead')).appendChild(el('tr'));
      cells(line).forEach(cell => inline(cell, head.appendChild(el('th'))));
      const body = table.appendChild(el('tbody'));
      for (i += 2; i < lines.length && lines[i].includes('|') && lines[i].trim(); i++) {
        const row = body.appendChild(el('tr'));
        cells(lines[i]).forEach(cell => inline(cell, row.appendChild(el('td'))));
      }
      continue;
    }
    if (/^\s*>/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) quote.push(lines[i].replace(/^\s*>\s?/, ''));
      markdown(quote.join('\n'), parent.appendChild(el('blockquote')));
      continue;
    }
    if (LIST.test(line)) {
      const stack = [];
      for (; i < lines.length; i++) {
        const item = LIST.exec(lines[i]);
        if (!item) {
          if (lines[i].trim() && stack.length && /^\s+/.test(lines[i])) {
            const last = stack[stack.length - 1].list.lastChild;
            last.append(document.createElement('br')); inline(lines[i].trim(), last); continue;
          }
          break;
        }
        const indent = item[1].replace(/\t/g, '  ').length;
        const ordered = /\d/.test(item[2]);
        while (stack.length && indent < stack[stack.length - 1].indent) stack.pop();
        let top = stack[stack.length - 1];
        if (!top || indent > top.indent) {
          const list = el(ordered ? 'ol' : 'ul');
          if (ordered && parseInt(item[2], 10) > 1) list.start = parseInt(item[2], 10);
          (top ? top.list.lastChild : parent).append(list);
          top = {indent, list}; stack.push(top);
        }
        inline(item[3], top.list.appendChild(el('li')));
      }
      continue;
    }
    const paragraph = parent.appendChild(el('p'));
    let first = true;
    for (; i < lines.length && lines[i].trim() && !LIST.test(lines[i]) && !/^\s*(#{1,6}\s|```|>)/.test(lines[i]); i++) {
      if (!first) paragraph.append(document.createElement('br'));
      inline(lines[i].trim(), paragraph); first = false;
    }
  }
}

function scrollDown() { scroller.scrollTop = scroller.scrollHeight; }
function message(role, text) {
  welcome.hidden = true;
  const row = el('div', 'msg ' + role);
  const body = el('div', 'body');
  if (role !== 'user') row.append(el('span', 'logo', 'AG'));
  row.append(body); conversation.append(row);
  if (role === 'assistant') markdown(text, body); else body.textContent = text;
  scrollDown();
  return body;
}
function technical(body, data) {
  const details = el('details');
  details.append(el('summary', '', 'Technical details'));
  details.append(el('div', '', data.tool_calls + ' tool calls · ' + data.tokens + ' tokens · trace ' + data.trace_id));
  if (data.mlflow_trace_id) details.append(el('div', '', 'MLflow trace ' + data.mlflow_trace_id + ' · conversation ' + data.conversation_id));
  if (data.evidence && data.evidence.length) details.append(el('pre', '', JSON.stringify(data.evidence, null, 2)));
  body.append(details);
}
function resize() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 192) + 'px'; }

fetch('/api/collection').then(async response => {
  if (!response.ok) throw new Error('Unable to load the collection');
  const data = await response.json();
  const scope = document.querySelector('#scope');
  scope.textContent = 'Bibliographic assistant · graph with ' + data.node_count +
    ' work' + (data.node_count === 1 ? '' : 's') + ' and ' + data.edge_count +
    ' citation' + (data.edge_count === 1 ? '' : 's');
  scope.title = 'Run ' + data.run_id + ' · build ' + data.graph_build_id;
}).catch(error => { document.querySelector('#scope').textContent = error.message; });

let conversationId = crypto.randomUUID();

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = send.disabled = reset.disabled = true;
  input.value = ''; resize();
  const messages = [...history, {role: 'user', content: question}];
  message('user', question);
  const pending = message('typing', '');
  pending.className = 'body typing'; pending.append(el('span'), el('span'), el('span'));
  try {
    const response = await fetch('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({messages, conversation_id: conversationId})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    history.push({role: 'user', content: question}, {role: 'assistant', content: data.answer});
    while (history.length > 10 || history.reduce((n, m) => n + m.content.length, 0) > 8000) history.splice(0, 2);
    pending.parentElement.remove();
    technical(message('assistant', data.answer), data);
  } catch (error) {
    pending.parentElement.remove();
    message('error', error.message);
  } finally {
    busy = send.disabled = reset.disabled = false; input.focus(); scrollDown();
  }
}

document.querySelector('#chat').onsubmit = event => { event.preventDefault(); ask(input.value.trim()); };
input.addEventListener('input', resize);
input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask(input.value.trim()); }
});
document.querySelectorAll('.example').forEach(button => { button.onclick = () => ask(button.textContent); });
reset.onclick = () => {
  conversationId = crypto.randomUUID();
  history.length = 0;
  conversation.querySelectorAll('.msg').forEach(node => node.remove());
  welcome.hidden = false; input.focus();
};
"""
