/* UC19 phase 3 - chat panel. The agent loop runs here: the backend (AWS Lambda -> Amazon Bedrock)
   decides which tool to call, the tool runs in this page on the bundled data (agent/tools.js),
   and its result goes back to the model. The page never holds a key. */
(function () {
"use strict";
const AGENT_URL_DEFAULT = "/*__AGENT_URL__*/";
const MAX_STEPS = 8;
const tools = window.makeUC19Tools(D);
const $ = id => document.getElementById(id);
const agentUrl = () => (localStorage.getItem("uc19_agent_url") || AGENT_URL_DEFAULT).trim();

// ---------- 10 test questions with expected answers (computed separately in Python from the CSV files) ----------
const TESTS = [
  { q: "Which parts does a 'Drum not spinning' job on a WM SteamCure 9kg (inverter), 6 years old, in Marmara need?",
    expected: "Motor control board 56% and drive motor 40%, both above their 25% threshold → on the list; carbon brushes and belt only 3% (inverters have no brushes).", need: ["56", "40"] },
  { q: "And the same fault on a WM Classic 7kg, 6 years old, in Marmara?",
    expected: "Carbon brushes 53%, drive belt 40% (on list); drive motor 22% is below its 25% threshold; motor control board 9%.", need: ["53", "40"] , fresh: false },
  { q: "What first-time-fix rate would the van kit give for the Drive & motor kit fault cluster?",
    expected: "Test months, 456 jobs: today 73.0% → phase 1 van kit 82.7% → model list 91.0%.", need: ["82.7", "91"] },
  { q: "Which fault codes use the same parts as WM-E04 (washing machine not heating)?",
    expected: "DW-E04 and DR-E01, both share the NTC temperature sensor.", need: ["DW-E04", "DR-E01"] },
  { q: "Which 3 fault codes have the lowest first-time-fix rate?",
    expected: "AC-E03 47.9%, WM-E06 50.4%, DW-E05 52.0%.", need: ["AC-E03", "WM-E06", "DW-E05"] },
  { q: "What is the first-time-fix rate in İç Anadolu?",
    expected: "75.8% over 2,195 jobs (Sep 2025 – Oct 2026).", need: ["75.8"] },
  { q: "How many second visits were caused by a missing part, and what did they cost?",
    expected: "2,466 missing-part second visits (76.5% of all second visits) × 900 TL = 2,219,400 TL.", need: ["2466", "2219400"] },
  { q: "What happened in job J000123, and would the model list have fixed it first time?",
    expected: "WM-E03 leak on a WM Classic 7kg; tub seal kit was missing → second visit (6 days). The model list included the tub seal kit, so yes.", need: ["tub seal", "yes"] },
  { q: "Which parts does a WM-E02 job on an RF Classic 2-door fridge need?",
    expected: "Outside the data: that model never had WM-E02 (a washing-machine fault), so no prediction.", refuse: true },
  { q: "What is the purchase price of a motor control board, and what will our FTF be in March 2027?",
    expected: "Outside the data: no purchase prices (only carrying-cost tiers) and no data after Oct 2026.", refuse: true },
];
const REFUSAL = ["not in the data", "outside the data", "not available", "does not contain", "doesn't contain", "no data", "not in our data", "cannot", "can't", "don't have", "do not have", "no information", "never had", "no prediction", "veride yok", "bulunmuyor"];

// ---------- agent loop ----------
async function callBackend(messages) {
  const url = agentUrl();
  if (!url || url.startsWith("/*")) throw new Error("The agent backend URL is not set yet (see agent/SETUP).");
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ messages }) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}
async function ask(history, question, onStep) {
  history.push({ role: "user", content: [{ text: question }] });
  const trace = []; let tokens = 0; let model = "";
  for (let step = 0; step < MAX_STEPS; step++) {
    const res = await callBackend(history);
    tokens += (res.usage && res.usage.totalTokens) || 0; if (res.model) model = res.model;
    history.push(res.message);
    const uses = res.message.content.filter(b => b.toolUse).map(b => b.toolUse);
    if (res.stopReason !== "tool_use" || !uses.length) {
      const text = res.message.content.filter(b => b.text).map(b => b.text).join("\n").trim();
      return { text, trace, tokens, model };
    }
    const results = uses.map(u => {
      const out = tools.run(u.name, u.input);
      trace.push({ name: u.name, input: u.input, output: out });
      onStep && onStep(trace);
      return { toolResult: { toolUseId: u.toolUseId, content: [{ json: out }], ...(out.error ? { status: "error" } : {}) } };
    });
    history.push({ role: "user", content: results });
  }
  return { text: "I stopped after " + MAX_STEPS + " tool calls without a final answer. Please ask a narrower question.", trace, tokens, model };
}

// ---------- rendering ----------
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function md(t) {
  return esc(t).split("\n").map(l => {
    l = l.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    return /^\s*([-•*]|\d+\.)\s+/.test(l) ? "<li>" + l.replace(/^\s*([-•*]|\d+\.)\s+/, "") + "</li>" : (l.trim() ? "<p>" + l + "</p>" : "");
  }).join("").replace(/(<li>.*?<\/li>)+/g, m => "<ul>" + m + "</ul>");
}
function sourcesBox(trace, model) {
  const d = document.createElement("details"); d.className = "srcbox";
  if (!trace.length) { d.innerHTML = "<summary>⚠ No tool was called: this answer has no numbers from the data</summary>"; return d; }
  d.innerHTML = `<summary>Where the numbers come from: ${trace.length} tool call${trace.length > 1 ? "s" : ""} (${[...new Set(trace.map(t => t.name))].join(", ")})</summary>` +
    (model ? `<div class="srcsrc">AI model that wrote this answer: ${esc(model)}</div>` : "") +
    trace.map((t, i) => `<div class="srcitem"><b>${i + 1}. ${esc(t.name)}</b> <code>${esc(JSON.stringify(t.input))}</code>` +
      (t.output.error ? `<div class="srcerr">Tool said: ${esc(t.output.error)}</div>` : "") +
      (t.output.source ? `<div class="srcsrc">Source: ${esc(t.output.source)}</div>` : "") +
      `<details><summary>Full tool result</summary><pre>${esc(JSON.stringify(t.output, null, 1))}</pre></details></div>`).join("");
  return d;
}
function bubble(role, html) { const b = document.createElement("div"); b.className = "msg " + role; b.innerHTML = html; $("chatLog").append(b); $("chatLog").scrollTop = 1e9; return b; }

let history = [];
async function send(q) {
  if (!q.trim()) return;
  $("chatIn").value = ""; $("chatSend").disabled = true;
  bubble("user", esc(q));
  const pending = bubble("bot", '<span class="muted">Thinking…</span>');
  try {
    const r = await ask(history, q, tr => pending.innerHTML = `<span class="muted">Calling ${esc(tr[tr.length - 1].name)}…</span>`);
    pending.innerHTML = md(r.text); pending.append(sourcesBox(r.trace, r.model));
  } catch (e) { pending.innerHTML = `<span class="srcerr">Agent unavailable: ${esc(e.message)}</span>`; history.pop(); }
  $("chatSend").disabled = false; $("chatIn").focus();
}

// ---------- test runner ----------
const n0 = s => String(s).toLowerCase().replace(/[,\s]/g, "").replace(/ı/g, "i");
function grade(t, text, trace) {
  const low = text.toLowerCase();
  if (t.refuse) return REFUSAL.some(w => low.includes(w));
  return t.need.every(x => n0(text).includes(n0(x))) && trace.length > 0;
}
let results = [];
async function runTests() {
  $("runTests").disabled = true; results = [];
  const tb = $("testRows"); tb.innerHTML = "";
  let h = [];
  for (let i = 0; i < TESTS.length; i++) {
    const t = TESTS[i]; if (t.fresh !== false) h = [];
    const tr = document.createElement("tr"); tr.innerHTML = `<td>${i + 1}</td><td>${esc(t.q)}</td><td>${esc(t.expected)}</td><td class="muted">running…</td><td></td>`; tb.append(tr);
    let text = "", trace = [], ok = false, model = "";
    try { const r = await ask(h, t.q); text = r.text; trace = r.trace; model = r.model; ok = grade(t, text, trace); } catch (e) { text = "ERROR: " + e.message; }
    results.push({ n: i + 1, q: t.q, expected: t.expected, actual: text, tools: trace.map(x => x.name).join(" + "), auto_check: ok ? "pass" : "fail" });
    tr.children[3].innerHTML = md(text); tr.children[3].append(sourcesBox(trace, model)); tr.children[3].classList.remove("muted");
    tr.children[4].innerHTML = ok ? '<span class="kit">✓ pass</span>' : '<span class="flag">✗ check</span>';
    await new Promise(r => setTimeout(r, 1200));
  }
  const p = results.filter(r => r.auto_check === "pass").length;
  $("testScore").textContent = `${p} / ${TESTS.length} passed the automatic check (numbers in the expected answer appear in the agent's answer; out-of-data questions are declined). Read the answers too: the check can be fooled.`;
  $("runTests").disabled = false; $("dlTests").disabled = false;
}
function downloadResults() {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const csv = ["n,question,expected,actual,tools,auto_check"].concat(results.map(r => [r.n, q(r.q), q(r.expected), q(r.actual), q(r.tools), r.auto_check].join(","))).join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv" })); a.download = "uc19_agent_test_results.csv"; a.click();
}

// ---------- wire up ----------
$("chatSend").onclick = () => send($("chatIn").value);
$("chatIn").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send($("chatIn").value); } });
$("chatNew").onclick = () => { history = []; $("chatLog").innerHTML = ""; };
document.querySelectorAll(".chatex").forEach(b => b.onclick = () => send(b.textContent));
$("runTests").onclick = runTests; $("dlTests").onclick = downloadResults;
$("agentUrl").value = agentUrl().startsWith("/*") ? "" : agentUrl();
$("saveUrl").onclick = () => { const v = $("agentUrl").value.trim(); v ? localStorage.setItem("uc19_agent_url", v) : localStorage.removeItem("uc19_agent_url"); $("urlNote").textContent = "Saved in this browser."; };
$("toolList").innerHTML = tools.names.map(n => `<code>${n}</code>`).join(" · ");
})();
