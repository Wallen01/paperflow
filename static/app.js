// 前端：左邊畫流程圖，右邊顯示原文；點方塊 → 右邊跳到對應段落並高亮。

const state = {
  paperId: null,
  index: null,       // 論文索引（章節、段落、公式）
  macro: null,       // 宏觀主幹
  subflows: {},      // 已生成的子流程 {父節點 id: 結果}
  expanded: new Set(),
  selected: null,
};

const $ = (id) => document.getElementById(id);
mermaid.initialize({ startOnLoad: false, securityLevel: "loose", flowchart: { htmlLabels: true, curve: "basis" } });

// ---------------- API ----------------
async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "發生錯誤");
  return data;
}

function setStatus(text) { $("status").textContent = text || ""; }
function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// ---------------- 讀取論文 ----------------
async function init() {
  const data = await api("/api/papers");
  $("paperSelect").innerHTML = data.papers.map((p) => `<option>${esc(p)}</option>`).join("");
  $("modeBadge").textContent = { mock: "示範模式（假模型）", groq: "Groq 模式", claude: "Claude 模式" }[data.mode] || data.mode;
}

async function loadPaper(body) {
  $("loadBtn").disabled = true;
  setStatus("正在建立索引並產生宏觀流程…（第一次需要幾秒到數十秒）");
  $("graph").innerHTML = '<p class="hint">產生中…</p>';
  try {
    const data = await api("/api/load", body);
    state.paperId = data.index.paper_id;
    state.index = data.index;
    state.macro = data.macro;
    state.subflows = {};
    state.expanded = new Set();
    state.selected = null;
    $("card").classList.add("hidden");
    renderPaper();
    await renderGraph(data.mermaid);
    const m = data.macro;
    setStatus(`宏觀流程${m.status === "verified" ? "已通過檢查" : "有部分出處待確認"}` +
      (m.from_cache ? "（讀取快取）" : `（花了 ${m.seconds} 秒）`));
  } catch (e) {
    setStatus("讀取失敗：" + e.message);
    $("graph").innerHTML = `<p class="err">${esc(e.message)}</p>`;
  } finally {
    $("loadBtn").disabled = false;
  }
}

// ---------------- 畫流程圖 ----------------
let renderCount = 0;
async function renderGraph(code) {
  if (!code) {
    const q = new URLSearchParams({ paper_id: state.paperId, expanded: [...state.expanded].join(",") });
    code = (await api("/api/graph?" + q)).mermaid;
  }
  try {
    const { svg } = await mermaid.render("g" + renderCount++, code);
    $("graph").innerHTML = svg;
  } catch (e) {
    $("graph").innerHTML = `<p class="err">圖表畫不出來：${esc(e.message)}</p><pre>${esc(code)}</pre>`;
    return;
  }
  bindGraphClicks();
  if (state.selected) markSelected(state.selected);
}

// 從 SVG 元素找回我們的節點 id
function nodeIdOf(el) {
  if (el.dataset && el.dataset.id) return el.dataset.id;
  const m = /^flowchart-(.+)-\d+$/.exec(el.id || "");
  return m ? m[1] : el.id;
}

function bindGraphClicks() {
  document.querySelectorAll("#graph .node").forEach((el) => {
    el.addEventListener("click", (ev) => { ev.stopPropagation(); selectNode(nodeIdOf(el)); });
  });
  // 已展開的大步驟是一個框（cluster），點框的標題也能選到它
  document.querySelectorAll("#graph .cluster").forEach((el) => {
    const id = nodeIdOf(el);
    if (findNode(id)) el.addEventListener("click", (ev) => { ev.stopPropagation(); selectNode(id); });
  });
}

function markSelected(id) {
  document.querySelectorAll("#graph .node.selected").forEach((el) => el.classList.remove("selected"));
  document.querySelectorAll("#graph .node").forEach((el) => {
    if (nodeIdOf(el) === id) el.classList.add("selected");
  });
}

// id 可能是大步驟（M2）或細節步驟（M2__s1）
function findNode(id) {
  if (!state.macro || !id) return null;
  const top = state.macro.flow.nodes.find((n) => n.id === id);
  if (top) return { node: top, parent: null };
  const [pid, cid] = id.split("__");
  const sub = state.subflows[pid];
  if (sub && cid) {
    const node = sub.flow.nodes.find((n) => n.id === cid);
    if (node) return { node, parent: pid };
  }
  return null;
}

// ---------------- 點選節點 ----------------
function selectNode(id) {
  const found = findNode(id);
  if (!found) return;
  state.selected = id;
  markSelected(id);
  showCard(id, found);
  highlightSource(found.node);
}

function citeText(n) {
  const bits = [];
  if (n.section) bits.push(`第 ${n.section} 節`);
  if (n.equations && n.equations.length) bits.push("公式 " + n.equations.map((e) => `(${e})`).join("、"));
  return bits.join("，") || "（沒有標註）";
}

function checksHtml(result) {
  if (!result || !result.checks) return "";
  const items = result.checks.map((c) => {
    const head = `第 ${c.attempt + 1} 次生成：${c.ok ? "✅ 通過" : "❌ 未通過"}`;
    const errs = c.errors.map((e) => `<li class="err">${esc(e)}</li>`).join("");
    const warns = c.warnings.map((e) => `<li class="small">${esc(e)}</li>`).join("");
    return `<li>${head}${errs || warns ? `<ul>${errs}${warns}</ul>` : ""}</li>`;
  }).join("");
  const u = result.usage || {};
  return `<details><summary>自動檢查紀錄（${result.checks.length} 次）</summary><ol>${items}</ol>
    <div class="small">呼叫模型 ${u.calls ?? "-"} 次，輸入 ${u.input_tokens ?? "-"} / 輸出 ${u.output_tokens ?? "-"} tokens，${result.seconds ?? "-"} 秒</div></details>`;
}

function showCard(id, { node, parent }) {
  const sub = state.subflows[id];
  const isExpanded = state.expanded.has(id);
  let statusTag = node.unverified
    ? '<span class="tag warn">⚠ 出處待確認：自動檢查沒通過，請自行核對原文</span>'
    : '<span class="tag ok">✓ 出處已通過檢查</span>';
  const parentInfo = parent ? `<div class="small">屬於大步驟：${esc(findNode(parent).node.label)}</div>` : "";

  let actions = "";
  if (!parent && node.expandable) {
    if (isExpanded) actions = `<button onclick="collapse('${id}')" class="ghost">收合細節</button>`;
    else actions = `<button id="expandBtn" onclick="expand('${id}')">${sub ? "展開細節（已暫存）" : "展開這一步的細節"}</button>`;
  }
  const subInfo = sub ? `<div style="margin-top:6px">細節流程：${sub.status === "verified"
    ? '<span class="tag ok">已通過檢查</span>' : '<span class="tag warn">部分出處待確認</span>'}
    ${sub.from_cache ? '<span class="tag cache">來自快取</span>' : ""}</div>${checksHtml(sub)}` : "";

  $("card").innerHTML = `
    <h3>${esc(node.label)}</h3>
    ${parentInfo}
    <div>${esc(node.detail)}</div>
    <div class="io">
      ${node.input ? `<b>輸入</b><span>${esc(node.input)}</span>` : ""}
      ${node.output ? `<b>產出</b><span>${esc(node.output)}</span>` : ""}
      <b>出處</b><span>${esc(citeText(node))}</span>
      ${node.evidence ? `<b>原文</b><span>「${esc(node.evidence)}」</span>` : ""}
    </div>
    ${statusTag}
    ${subInfo}
    ${!parent && !sub ? checksHtml(state.macro).replace("自動檢查紀錄", "宏觀流程的自動檢查紀錄") : ""}
    <div class="actions">${actions}</div>`;
  $("card").classList.remove("hidden");
}

// ---------------- 展開 / 收合 ----------------
async function expand(id) {
  const btn = $("expandBtn");
  if (btn) { btn.disabled = true; btn.textContent = "產生細節中（含自動檢查）…"; }
  document.querySelectorAll("#graph .node").forEach((el) => { if (nodeIdOf(el) === id) el.classList.add("loading"); });
  setStatus("正在產生細節流程…");
  try {
    const sub = await api("/api/expand", { paper_id: state.paperId, node_id: id });
    state.subflows[id] = sub;
    state.expanded.add(id);
    await renderGraph();
    selectNode(id);
    const tries = sub.checks.length;
    setStatus(sub.from_cache ? "從快取讀取，立即展開" :
      `細節流程完成：生成 ${tries} 次，${sub.status === "verified" ? "已通過檢查" : "重試後仍未通過，已標成灰色待確認"}`);
  } catch (e) {
    setStatus("展開失敗：" + e.message);
    if (btn) { btn.disabled = false; btn.textContent = "再試一次"; }
  }
}

async function collapse(id) {
  state.expanded.delete(id);
  await renderGraph();
  selectNode(id);
}

// ---------------- 右側原文 ----------------
function renderPaper() {
  const idx = state.index;
  let html = `<h2>${esc(idx.title)}</h2>`;
  for (const sid of idx.order) {
    const s = idx.sections[sid];
    const h = `h${Math.min(s.level + 1, 4)}`;
    html += `<div class="sec" data-sec="${esc(sid)}"><${h}>${esc(s.full_title)}</${h}>`;
    for (const b of s.blocks) {
      if (b.kind === "equation") {
        html += `<div class="eq" data-eq="${esc(b.eq_label || "")}" data-block="${esc(b.id)}">${esc(b.text)}</div>`;
      } else if (b.text.startsWith(">")) {
        html += `<blockquote data-block="${esc(b.id)}">${esc(b.text.replace(/^>\s?/gm, ""))}</blockquote>`;
      } else {
        html += `<p data-block="${esc(b.id)}">${esc(b.text)}</p>`;
      }
    }
    html += "</div>";
  }
  $("paper").innerHTML = html;
  if (window.renderMathInElement) {
    renderMathInElement($("paper"), {
      delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
      throwOnError: false,
    });
  }
}

function norm(s) { return String(s || "").toLowerCase().replace(/[\s,.;:()"'，。；：（）「」]+/g, ""); }

function highlightSource(node) {
  const paper = $("paper");
  paper.querySelectorAll(".hl, .hl-strong, .hl-para").forEach((el) => el.classList.remove("hl", "hl-strong", "hl-para"));
  if (!node.section) return;
  const secEl = paper.querySelector(`.sec[data-sec="${CSS.escape(node.section)}"]`);
  if (!secEl) return;
  secEl.classList.add("hl");
  // 高亮公式
  let first = null;
  for (const eq of node.equations || []) {
    const lab = String(eq).replace(/[^\w]/g, "").toLowerCase();
    paper.querySelectorAll(`.eq[data-eq="${CSS.escape(lab)}"]`).forEach((el) => {
      el.classList.add("hl-strong");
      first = first || el;
    });
  }
  // 高亮含有原文片段的段落
  const ev = norm(node.evidence);
  if (ev) {
    secEl.querySelectorAll("p").forEach((p) => {
      if (norm(p.textContent).includes(ev.slice(0, 40))) { p.classList.add("hl-para"); first = first || p; }
    });
  }
  // 只捲動右側原文區，不要動到整個頁面
  const target = first || secEl;
  const top = target.getBoundingClientRect().top - paper.getBoundingClientRect().top + paper.scrollTop;
  paper.scrollTo({ top: Math.max(0, top - paper.clientHeight / 3), behavior: "smooth" });
}

// ---------------- 事件 ----------------
$("loadBtn").addEventListener("click", () => loadPaper({ name: $("paperSelect").value }));
$("pasteBtn").addEventListener("click", () => $("pasteDialog").showModal());
$("pasteGo").addEventListener("click", () => {
  const text = $("pasteText").value.trim();
  if (text) loadPaper({ text });
});
window.expand = expand;
window.collapse = collapse;
init().catch((e) => setStatus("連不上伺服器：" + e.message));
