"""Browser-only graph explorer; untrusted metadata is rendered as text."""

JS = r"""
const tabChat = document.querySelector('#tab-chat');
const tabGraph = document.querySelector('#tab-graph');
const graphView = document.querySelector('#graph-view');
const graphForm = document.querySelector('#graph-form');
const graphStatus = document.querySelector('#graph-status');
const canvas = document.querySelector('#graph-canvas');
const context = canvas.getContext('2d');
const detail = document.querySelector('#graph-detail');
const nextPage = document.querySelector('#graph-next');
const relation = document.querySelector('#graph-relation');
let graph = null, pageAfter = '', loaded = false, positions = [], selectedNode = null;
let panX = 0, panY = 0, zoom = 1, dragging = null, moved = false, animation = 0, sequence = 0;

tabChat.onclick = () => {
  graphView.hidden = true; scroller.hidden = false; document.querySelector('#chat-footer').hidden = false;
  reset.hidden = false; tabChat.setAttribute('aria-selected', 'true'); tabGraph.setAttribute('aria-selected', 'false');
};
tabGraph.onclick = () => {
  graphView.hidden = false; scroller.hidden = true; document.querySelector('#chat-footer').hidden = true;
  reset.hidden = true; tabGraph.setAttribute('aria-selected', 'true'); tabChat.setAttribute('aria-selected', 'false');
  if (!loaded) loadGraph(''); else { resizeGraph(); drawGraph(); }
};

async function postGraph(url, data) {
  const response = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)});
  const contentType = response.headers.get('content-type') || '';
  if (!contentType.toLowerCase().includes('application/json')) {
    throw new Error('Unexpected response from the service (HTTP ' + response.status +
      '). Check your Databricks session and the app logs.');
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Unable to load the graph');
  return result;
}

async function loadGraph(after, focus = '') {
  const request = ++sequence;
  graphStatus.textContent = 'Loading graph...';
  nextPage.disabled = true;
  try {
    const data = await postGraph('/api/graph', {
      query: document.querySelector('#graph-query').value.trim(),
      kind: document.querySelector('#graph-kind').value, after,
      k: Number(document.querySelector('#graph-k').value), relation: relation.value, focus
    });
    if (request !== sequence) return;
    graph = data; pageAfter = after; loaded = true; selectedNode = null;
    nextPage.hidden = !data.next_after; nextPage.disabled = false;
    const notes = [data.nodes.length + ' node' + (data.nodes.length === 1 ? '' : 's') + ' on this page'];
    if (data.focus) notes.push('citation neighborhood of the selected paper');
    if (after || data.next_after) notes.push('pages of 1500 nodes: relations only between visible nodes');
    if (data.neighborhood_truncated) notes.push('incomplete neighborhood: exploration limit reached');
    if (data.citation_truncated) notes.push('citations limited to the first 500');
    if (data.tag_truncated) notes.push('tag edges limited to the first 2000');
    if (data.embedding_count !== null) notes.push('cosine similarity among visible nodes: ' +
      data.embedding_count + '/' + data.nodes.length + ' with embeddings');
    graphStatus.textContent = notes.join(' · ');
    positions = data.nodes.map(node => ({...node, x: 0, y: 0, vx: 0, vy: 0}));
    seedLayout();
    panX = panY = 0; zoom = 1; moved = false;
    showList(); resizeGraph(); animateGraph();
  } catch (error) {
    if (request !== sequence) return;
    graphStatus.textContent = 'Error: ' + error.message;
    nextPage.disabled = false;
  }
}
graphForm.onsubmit = event => { event.preventDefault(); loadGraph(''); };
nextPage.onclick = () => { if (graph && graph.next_after) loadGraph(graph.next_after); };
for (const control of graphForm.querySelectorAll('input, select')) {
  control.addEventListener('input', () => { nextPage.disabled = true; });
}
relation.onchange = () => { if (loaded) loadGraph(pageAfter, graph && graph.focus || ''); };

function showList() {
  selectedNode = null;
  detail.replaceChildren(el('h3', '', 'Explore papers'), el('p', '', 'Select a node in the graph or list.'));
  const listDetails = el('details'); listDetails.open = true; listDetails.append(el('summary', '', 'Node list'));
  const list = el('div'); list.id = 'graph-list';
  positions.forEach(node => {
    const button = el('button', '', node.title || node.node_id); button.type = 'button';
    button.onclick = () => selectNode(node); list.append(button);
  });
  listDetails.append(list); detail.append(listDetails);
}
async function selectNode(node) {
  selectedNode = node.node_id; drawGraph();
  const current = selectedNode;
  detail.replaceChildren(el('h3', '', node.title), el('p', '', 'Loading details...'));
  try {
    const paper = await postGraph('/api/graph/paper', {node_id: node.node_id});
    if (current !== selectedNode) return;
    detail.replaceChildren(el('h3', '', paper.title));
    detail.append(el('p', '', (paper.authors || []).join(', ') || 'Authors unavailable'));
    detail.append(el('p', '', [paper.publication_year, paper.kind].filter(Boolean).join(' · ')));
    if ((paper.tags || []).length) detail.append(el('p', '', 'Tag: ' + paper.tags.join(', ')));
    detail.append(el('h4', '', 'Abstract'), el('p', '', paper.abstract || 'Not available'));
    detail.append(el('h4', '', 'Summary'), el('p', '', paper.summary || 'Not available'));
    const connections = graph.edges.filter(edge => edge.source === current || edge.target === current);
    if (connections.length) {
      const section = el('details'); section.append(el('summary', '', 'Visible connections (' + connections.length + ')'));
      const titles = new Map(positions.map(n => [n.node_id, n.title]));
      for (const edge of connections) {
        const other = edge.source === current ? edge.target : edge.source;
        const description = edge.type === 'tag' ? 'Tag: ' + edge.tags.join(', ') :
          edge.type === 'similarity' ? 'Cosine similarity: ' + edge.score.toFixed(3) :
          edge.source === current ? 'Cites' : 'Cited by';
        section.append(el('p', '', description + ' · ' + (titles.get(other) || other)));
      }
      detail.append(section);
    }
    const expand = el('button', '', 'Explore paper citations');
    expand.type = 'button'; expand.onclick = () => { relation.value = 'citation'; loadGraph('', current); }; detail.append(expand);
    for (const url of paper.urls || []) {
      try {
        const parsed = new URL(url);
        if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') continue;
        const link = el('a', '', 'Open source'); link.href = parsed.href;
        link.target = '_blank'; link.rel = 'noopener noreferrer'; detail.append(link, el('br'));
      } catch (_) { /* Invalid metadata is not a navigable link. */ }
    }
    const back = el('button', '', 'Back to list'); back.type = 'button'; back.onclick = showList;
    detail.append(back);
  } catch (error) {
    if (current === selectedNode) detail.replaceChildren(el('p', '', 'Error: ' + error.message),
      Object.assign(el('button', '', 'Back to list'), {onclick: showList}));
  }
}
function resizeGraph() {
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width)); canvas.height = Math.max(1, Math.round(rect.height));
}
window.addEventListener('resize', () => { if (!graphView.hidden) { resizeGraph(); drawGraph(); } });
function drawGraph() {
  if (!graph || graphView.hidden) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.save(); context.translate(canvas.width / 2 + panX, canvas.height / 2 + panY); context.scale(zoom, zoom);
  const byId = new Map(positions.map(n => [n.node_id, n]));
  const colors = {citation: '#a5b4c5', tag: '#e6b866', similarity: '#9279e7'};
  for (const edge of graph.edges) {
    const a = byId.get(edge.source), b = byId.get(edge.target);
    if (!a || !b) continue;
    context.strokeStyle = colors[edge.type]; context.globalAlpha = .5; context.lineWidth = 1 / zoom;
    const dx = b.x - a.x, dy = b.y - a.y;
    context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke();
    if (edge.type === 'citation') {
      const angle = Math.atan2(dy, dx), x = b.x - 8 * Math.cos(angle), y = b.y - 8 * Math.sin(angle);
      context.beginPath(); context.moveTo(x, y); context.lineTo(x - 7 * Math.cos(angle - .4), y - 7 * Math.sin(angle - .4));
      context.moveTo(x, y); context.lineTo(x - 7 * Math.cos(angle + .4), y - 7 * Math.sin(angle + .4)); context.stroke();
    }
  }
  context.globalAlpha = 1;
  for (const node of positions) {
    context.fillStyle = {selected: '#4f8cff', external: '#49bd9c', unresolved: '#d99b69'}[node.kind] || '#aaa';
    context.beginPath(); context.arc(node.x, node.y, node.node_id === selectedNode ? 9 : 6, 0, 2 * Math.PI); context.fill();
    if (node.node_id === selectedNode) { context.fillStyle = '#e6edf5'; context.font = '12px sans-serif'; context.fillText(node.title.slice(0, 45), node.x + 10, node.y - 8); }
  }
  context.restore();
}
function seedLayout() {
  const byId = new Map(positions.map(n => [n.node_id, n]));
  const adjacency = new Map(positions.map(n => [n.node_id, []]));
  for (const edge of graph.edges) {
    if (!adjacency.has(edge.source) || !adjacency.has(edge.target)) continue;
    adjacency.get(edge.source).push(edge.target); adjacency.get(edge.target).push(edge.source);
  }
  const visited = new Set(), components = [];
  for (const node of positions) {
    if (visited.has(node.node_id)) continue;
    const queue = [node.node_id], component = []; visited.add(node.node_id);
    for (let i = 0; i < queue.length; i++) {
      component.push(byId.get(queue[i]));
      for (const other of adjacency.get(queue[i])) if (!visited.has(other)) {
        visited.add(other); queue.push(other);
      }
    }
    components.push(component);
  }
  components.sort((a, b) => b.length - a.length);
  let x = 0, y = 0, rowHeight = 0;
  const width = Math.max(600, Math.sqrt(positions.length) * 90);
  for (const component of components) {
    const radius = Math.max(45, Math.sqrt(component.length) * 30 + 35);
    if (x + 2 * radius > width && x > 0) { x = 0; y += rowHeight + 50; rowHeight = 0; }
    const bounds = {left: x + 10, right: x + 2 * radius - 10, top: y + 10, bottom: y + 2 * radius - 10};
    component.forEach((node, i) => {
      const r = component.length === 1 ? 0 : 20 * Math.sqrt(i);
      node.x = x + radius + Math.cos(i * 2.4) * r;
      node.y = y + radius + Math.sin(i * 2.4) * r;
      node.bounds = bounds;
    });
    x += 2 * radius + 50; rowHeight = Math.max(rowHeight, 2 * radius);
  }
  if (positions.length) {
    const cx = (Math.min(...positions.map(n => n.x)) + Math.max(...positions.map(n => n.x))) / 2;
    const cy = (Math.min(...positions.map(n => n.y)) + Math.max(...positions.map(n => n.y))) / 2;
    positions.forEach(n => { n.x -= cx; n.y -= cy; });
    for (const component of components) {
      const bounds = component[0].bounds;
      bounds.left -= cx; bounds.right -= cx; bounds.top -= cy; bounds.bottom -= cy;
    }
  }
}
function fitGraph() {
  if (!positions.length) return;
  const minX = Math.min(...positions.map(n => n.x)), maxX = Math.max(...positions.map(n => n.x));
  const minY = Math.min(...positions.map(n => n.y)), maxY = Math.max(...positions.map(n => n.y));
  zoom = Math.max(.1, Math.min(1, (canvas.width - 40) / Math.max(1, maxX - minX),
    (canvas.height - 40) / Math.max(1, maxY - minY)));
  panX = -(minX + maxX) / 2 * zoom; panY = -(minY + maxY) / 2 * zoom;
}
function animateGraph() {
  cancelAnimationFrame(animation); let frame = 0, interacted = false;
  const step = () => {
    if (!graph || graphView.hidden) return;
    if (frame++ >= 120) { if (!interacted) fitGraph(); drawGraph(); return; }
    if (dragging || moved) interacted = true;
    const byId = new Map(positions.map(n => [n.node_id, n]));
    const grid = new Map(), cellSize = 120;
    for (const a of positions) {
      const gx = Math.floor(a.x / cellSize), gy = Math.floor(a.y / cellSize);
      for (let x = gx - 1; x <= gx + 1; x++) for (let y = gy - 1; y <= gy + 1; y++) {
        for (const b of grid.get(x + ',' + y) || []) {
          const dx = a.x - b.x || .01, dy = a.y - b.y || .01;
          const distance = Math.max(10, Math.hypot(dx, dy));
          if (distance > cellSize) continue;
          const force = Math.min(3, 3000 / (distance * distance));
          a.vx += dx / distance * force; a.vy += dy / distance * force;
          b.vx -= dx / distance * force; b.vy -= dy / distance * force;
        }
      }
      const key = gx + ',' + gy;
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push(a);
    }
    for (const edge of graph.edges) {
      const a = byId.get(edge.source), b = byId.get(edge.target);
      if (!a || !b) continue;
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.max(1, Math.hypot(dx, dy));
      const force = Math.max(-1, Math.min(1, (d - 65) * .015));
      a.vx += dx * force / d; a.vy += dy * force / d; b.vx -= dx * force / d; b.vy -= dy * force / d;
    }
    for (const n of positions) {
      if (dragging && dragging.node === n) continue;
      n.vx *= .8; n.vy *= .8;
      n.x = Math.max(n.bounds.left, Math.min(n.bounds.right, n.x + n.vx));
      n.y = Math.max(n.bounds.top, Math.min(n.bounds.bottom, n.y + n.vy));
    }
    drawGraph(); animation = requestAnimationFrame(step);
  }; fitGraph(); step();
}
function graphPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {x: (event.clientX - rect.left - canvas.width / 2 - panX) / zoom,
    y: (event.clientY - rect.top - canvas.height / 2 - panY) / zoom};
}
canvas.onpointerdown = event => {
  canvas.setPointerCapture(event.pointerId); const p = graphPoint(event);
  const node = [...positions].reverse().find(n => Math.hypot(n.x - p.x, n.y - p.y) < 12 / zoom);
  dragging = {node, x: event.clientX, y: event.clientY}; moved = false;
};
canvas.onpointermove = event => {
  if (!dragging) return;
  const dx = event.clientX - dragging.x, dy = event.clientY - dragging.y;
  if (Math.abs(dx) + Math.abs(dy) > 1) moved = true;
  if (dragging.node) { dragging.node.x += dx / zoom; dragging.node.y += dy / zoom; }
  else { panX += dx; panY += dy; }
  dragging.x = event.clientX; dragging.y = event.clientY; drawGraph();
};
canvas.onpointerup = () => { if (dragging && dragging.node && !moved) selectNode(dragging.node); dragging = null; };
canvas.onwheel = event => { event.preventDefault(); moved = true; zoom = Math.max(.1, Math.min(4, zoom * (event.deltaY < 0 ? 1.1 : .9))); drawGraph(); };
"""
