let latestPeers = [];
let latestDetectedAgents = [];
let latestDiscoveredServers = [];
let selectedHfFormat = 'auto';
let chatHistory = [];
let currentPreviewFile = null;
let attachedContext = null;
let chatMode = 'chat';
let pendingApplyCodeId = null;
let activeRequestController = null;
let agentSuggestDismissed = false;
let currentSessionId = null;

const SESSIONS_KEY = 'locail_studio_sessions_v1';
const GEN_SETTINGS_KEY = 'locail_studio_gen_v1';

let attachedImages = [];
let latestWorkspaceFiles = [];
let activeRunId = null;
let refreshInFlight = false;
let lastSlowRefreshAt = 0;
let cachedSlowState = null;
let lastBackendsSig = '';
let renderSeq = 0;

function extractMessageText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .filter(p => p && p.type === 'text' && typeof p.text === 'string')
      .map(p => p.text)
      .join('\n');
  }
  return '';
}

function countMessageImages(content) {
  if (!Array.isArray(content)) return 0;
  return content.filter(p => p && (p.type === 'image_url' || p.type === 'input_image')).length;
}

function toggleToolsMenu() {
  const dd = document.getElementById('toolsDropdown');
  if (dd) dd.classList.toggle('open');
}

function closeToolsMenu() {
  const dd = document.getElementById('toolsDropdown');
  if (dd) dd.classList.remove('open');
}

function updateContextMeter() {
  const el = document.getElementById('ctxMeterLabel');
  if (!el) return;
  const histChars = chatHistory.reduce((acc, m) => acc + extractMessageText(m.content).length + countMessageImages(m.content) * 1200, 0);
  const inputChars = (document.getElementById('chatInput')?.value || '').length;
  const attachChars = attachedContext ? (attachedContext.content || '').length : 0;
  const approxTok = Math.round((histChars + inputChars + attachChars) / 4);
  const kStr = approxTok >= 1000 ? `${(approxTok / 1000).toFixed(1)}k` : `${approxTok}`;
  el.textContent = `~${kStr} / 32k tok${attachedImages.length ? ` · ${attachedImages.length} image(s)` : ''}`;
  el.style.color = approxTok > 22000 ? 'var(--amber)' : 'var(--muted)';
}

function loadGenSettings() {
  try {
    const s = JSON.parse(localStorage.getItem(GEN_SETTINGS_KEY) || '{}');
    if (document.getElementById('genTemp') && s.temperature != null) document.getElementById('genTemp').value = s.temperature;
    if (document.getElementById('genMaxTokens') && s.max_tokens != null) document.getElementById('genMaxTokens').value = s.max_tokens;
    if (document.getElementById('genSystemPrompt') && s.system_prompt != null) document.getElementById('genSystemPrompt').value = s.system_prompt;
    if (document.getElementById('genTestEscalate') && s.test_gated_escalate != null) document.getElementById('genTestEscalate').checked = !!s.test_gated_escalate;
  } catch {}
}

function getGenSettings() {
  const temperature = parseFloat(document.getElementById('genTemp')?.value || '0.2');
  const max_tokens = parseInt(document.getElementById('genMaxTokens')?.value || '4096', 10);
  const system_prompt = (document.getElementById('genSystemPrompt')?.value || '').trim();
  const test_gated_escalate = !!(document.getElementById('genTestEscalate')?.checked);
  return {
    temperature: Number.isFinite(temperature) ? temperature : 0.2,
    max_tokens: Number.isFinite(max_tokens) ? max_tokens : 4096,
    system_prompt,
    test_gated_escalate
  };
}

function saveGenSettings() {
  try { localStorage.setItem(GEN_SETTINGS_KEY, JSON.stringify(getGenSettings())); } catch {}
}

function toggleGenSettings() {
  const bar = document.getElementById('genSettingsBar');
  if (!bar) return;
  bar.style.display = bar.style.display === 'none' ? 'flex' : 'none';
}

function loadAllSessions() {
  try {
    const arr = JSON.parse(localStorage.getItem(SESSIONS_KEY) || '[]');
    return Array.isArray(arr) ? arr : [];
  } catch { return []; }
}

function sanitizeMessagesForStorage(messages) {
  return (messages || []).map(m => {
    const imgCount = countMessageImages(m.content);
    const plain = extractMessageText(m.content);
    const safeContent = imgCount > 0
      ? `${plain}${plain ? '\n' : ''}[Attached ${imgCount} image(s)]`
      : plain;
    const copy = { ...m, content: safeContent };
    if (copy.richHtml && copy.richHtml.length > 36000) {
      delete copy.richHtml;
    }
    return copy;
  });
}

function writeAllSessions(arr) {
  const capped = arr.slice(0, 30);
  try {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(capped));
  } catch {
    try {
      const slim = capped.slice(0, 10).map(s => ({
        ...s,
        messages: (s.messages || []).map(({ richHtml, ...rest }) => rest)
      }));
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(slim));
    } catch {}
  }
}

function saveCurrentSession() {
  if (!chatHistory.length) return;
  if (!currentSessionId) currentSessionId = 'chat-' + Date.now().toString(36);
  const firstUser = chatHistory.find(m => m.role === 'user');
  const firstText = extractMessageText(firstUser?.content) || 'New Chat';
  const title = firstText.replace(/\s+/g, ' ').trim().slice(0, 42) || 'New Chat';
  const sessions = loadAllSessions().filter(s => s.id !== currentSessionId);
  sessions.unshift({
    id: currentSessionId,
    title,
    updatedAt: Date.now(),
    model: document.getElementById('chatModel')?.value || 'auto',
    messages: sanitizeMessagesForStorage(chatHistory)
  });
  writeAllSessions(sessions);
  renderSessionPicker();
}

function renderSessionPicker() {
  const list = document.getElementById('sidebarChatsList');
  if (!list) return;
  const sessions = loadAllSessions();
  if (!sessions.length) {
    list.innerHTML = `<div class="meta" style="padding:4px 10px;font-size:11.5px;">No saved chats yet.</div>`;
    updateContextMeter();
    return;
  }
  list.innerHTML = sessions.map(s => {
    const escId = s.id.replace(/'/g, "\\'");
    const activeCls = s.id === currentSessionId ? 'active' : '';
    return `<div class="sidebar-chat-item ${activeCls}" onclick="switchChatSession('${escId}')">
      <span class="sidebar-chat-title">${escapeHtml(s.title)}</span>
      <button class="btn-sm btn-ghost" style="padding:0 4px;font-size:11px;" onclick="event.stopPropagation();deleteSessionById('${escId}')" title="Delete chat">✕</button>
    </div>`;
  }).join('');
  updateContextMeter();
}

function deleteSessionById(id) {
  const remaining = loadAllSessions().filter(s => s.id !== id);
  writeAllSessions(remaining);
  if (id === currentSessionId) {
    if (remaining.length) {
      switchChatSession(remaining[0].id);
    } else {
      currentSessionId = null;
      chatHistory = [];
      renderChatHistoryFromState();
      renderSessionPicker();
    }
  } else {
    renderSessionPicker();
  }
}

function copyTextB64(b64) {
  try {
    const txt = decodeURIComponent(escape(atob(b64)));
    navigator.clipboard.writeText(txt);
    toast('Copied message to clipboard');
  } catch { toast('Copy failed', 'err'); }
}

function editAndRerun(msgIndex) {
  const msg = chatHistory[msgIndex];
  if (!msg || msg.role !== 'user') return;
  const input = document.getElementById('chatInput');
  input.value = extractMessageText(msg.content);
  chatHistory = chatHistory.slice(0, msgIndex);
  renderChatHistoryFromState();
  saveCurrentSession();
  input.focus();
  toast('Loaded prompt for editing — tweak and press Send.');
}

async function regenerateAt(assistantIndex) {
  let userIdx = assistantIndex - 1;
  while (userIdx >= 0 && chatHistory[userIdx].role !== 'user') userIdx--;
  if (userIdx < 0) return;
  const promptText = extractMessageText(chatHistory[userIdx].content);
  chatHistory = chatHistory.slice(0, userIdx);
  renderChatHistoryFromState();
  document.getElementById('chatInput').value = promptText;
  await sendMessage();
}

function renderChatHistoryFromState() {
  const log = document.getElementById('chatLog');
  if (!log) return;
  if (!chatHistory.length) {
    log.innerHTML = `<div class="empty-state"><div class="empty-badge">Zero-Clutter · Multi-GPU · Local-First</div><div class="empty-title">What are we building today?</div><div class="empty-sub">Type a message or try slash commands: <code>/review</code>, <code>/plan</code>, <code>/compact</code>, <code>/clear</code>.</div></div>`;
    return;
  }
  const model = document.getElementById('chatModel')?.value || 'auto';
  log.innerHTML = chatHistory.map((m, idx) => {
    const msgText = extractMessageText(m.content);
    const imgCount = countMessageImages(m.content);
    const b64 = btoa(unescape(encodeURIComponent(msgText)));
    if (m.role === 'user') {
      const imgBadge = imgCount ? `<div class="meta" style="margin-top:4px;color:var(--emerald);">[+${imgCount} attached image(s)]</div>` : '';
      return `<div class="msg user">
        <div class="msg-head"><span>You</span><button class="btn-sm btn-ghost" onclick="editAndRerun(${idx})">Edit &amp; Re-run</button></div>
        ${escapeHtml(msgText)}${imgBadge}
      </div>`;
    }
    const prevUser = idx > 0 ? extractMessageText(chatHistory[idx - 1]?.content) : '';
    const pB64 = btoa(unescape(encodeURIComponent(prevUser)));
    const bodyContent = m.richHtml ? m.richHtml : renderMarkdown(msgText, `hist_${idx}`);
    return `<div class="msg assistant">
      <div class="msg-head"><span>${escapeHtml(m.label || 'Assistant')}</span><span>${escapeHtml(m.meta || 'Saved')}</span></div>
      <div class="msg-body">${bodyContent}</div>
      <div style="margin-top:8px;display:flex;justify-content:flex-end;gap:6px;">
        <button class="btn-sm btn-ghost" onclick="copyTextB64('${b64}')">Copy</button>
        <button class="btn-sm btn-ghost" onclick="regenerateAt(${idx})">Retry</button>
        <button class="btn-sm btn-ghost" title="Save this Q&amp;A so your local GPUs reuse it as an example and can fine-tune (LoRA) on it later" onclick="saveGoldenFromChat('${escapeHtml(model)}','${pB64}','${b64}')">★ Teach Local AI</button>
      </div>
    </div>`;
  }).join('');
  log.scrollTop = log.scrollHeight;
}

function switchChatSession(id) {
  const s = loadAllSessions().find(x => x.id === id);
  if (!s) return;
  currentSessionId = s.id;
  chatHistory = Array.isArray(s.messages) ? s.messages.slice() : [];
  renderChatHistoryFromState();
  renderSessionPicker();
}

function newChatSession() {
  currentSessionId = 'chat-' + Date.now().toString(36);
  chatHistory = [];
  renderChatHistoryFromState();
  renderSessionPicker();
}

function deleteCurrentSession() {
  if (!currentSessionId) return clearChat();
  const remaining = loadAllSessions().filter(s => s.id !== currentSessionId);
  writeAllSessions(remaining);
  if (remaining.length) {
    switchChatSession(remaining[0].id);
  } else {
    currentSessionId = null;
    chatHistory = [];
    renderChatHistoryFromState();
    renderSessionPicker();
  }
  toast('Deleted chat session.');
}

function compactChatHistory() {
  if (chatHistory.length <= 4) {
    toast('Chat is already short — nothing to compact.', 'ok');
    return;
  }
  const older = chatHistory.slice(0, -2);
  const recent = chatHistory.slice(-2);
  const summaryLines = older.map(m => `${m.role === 'user' ? 'User' : 'Assistant'}: ${extractMessageText(m.content).replace(/\s+/g, ' ').slice(0, 140)}`);
  chatHistory = [
    { role: 'user', content: `[Compacted earlier conversation (${older.length} messages)]\n` + summaryLines.join('\n') },
    ...recent
  ];
  saveCurrentSession();
  renderChatHistoryFromState();
  toast(`Compacted ${older.length} earlier messages.`);
}

function setStreamingState(running) {
  const sendBtn = document.getElementById('sendBtn');
  const stopBtn = document.getElementById('stopBtn');
  if (sendBtn) sendBtn.style.display = running ? 'none' : '';
  if (stopBtn) stopBtn.style.display = running ? '' : 'none';
}

function stopGeneration() {
  if (activeRunId) {
    fetch('/api/runs/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: activeRunId })
    }).catch(() => {});
    activeRunId = null;
  }
  if (activeRequestController) {
    activeRequestController.abort();
    activeRequestController = null;
  }
  setStreamingState(false);
  toast('Stopped generation & notified backend.');
}

function handleComposerInput() {
  checkAgentSuggestion();
  updateContextMeter();
  const popup = document.getElementById('atFilePopup');
  const input = document.getElementById('chatInput');
  if (!popup || !input) return;
  const val = input.value;
  const m = val.match(/(?:^|\s)@([A-Za-z0-9_.\-\/]*)$/);
  if (!m || !latestWorkspaceFiles.length) {
    popup.style.display = 'none';
    return;
  }
  const q = m[1].toLowerCase();
  const matches = latestWorkspaceFiles.filter(f => f.path.toLowerCase().includes(q)).slice(0, 8);
  if (!matches.length) {
    popup.style.display = 'none';
    return;
  }
  popup.style.display = 'flex';
  popup.innerHTML = matches.map(f => {
    const esc = f.path.replace(/'/g, "\\'");
    return `<div class="file-row" onclick="selectAtFile('${esc}')"><span>@${escapeHtml(f.path)}</span><span class="meta">${fmtBytes(f.size)}</span></div>`;
  }).join('');
}

async function selectAtFile(relPath) {
  const popup = document.getElementById('atFilePopup');
  if (popup) popup.style.display = 'none';
  const input = document.getElementById('chatInput');
  if (input) {
    input.value = input.value.replace(/@[A-Za-z0-9_.\-\/]*$/, '').trimEnd() + (input.value.trim() ? ' ' : '');
  }
  const ws = document.getElementById('chatWorkspace')?.value;
  if (!ws) return;
  const r = await fetch('/api/workspace/file?workspace=' + encodeURIComponent(ws) + '&rel=' + encodeURIComponent(relPath));
  if (!r.ok) return;
  const data = await r.json();
  attachedContext = data;
  renderAttachedBar();
  toast('Attached ' + relPath);
  input?.focus();
}

function handleComposerPaste(e) {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type && item.type.startsWith('image/')) {
      e.preventDefault();
      const file = item.getAsFile();
      if (!file) continue;
      const reader = new FileReader();
      reader.onload = () => {
        attachedImages.push({ name: file.name || 'pasted-image.png', dataUrl: reader.result });
        renderAttachedBar();
        toast('Attached pasted image (triggers vision routing).');
      };
      reader.readAsDataURL(file);
    }
  }
}

function handleComposerDrop(e) {
  e.preventDefault();
  const files = e.dataTransfer?.files || [];
  for (const file of files) {
    if (file.type && file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = () => {
        attachedImages.push({ name: file.name, dataUrl: reader.result });
        renderAttachedBar();
      };
      reader.readAsDataURL(file);
    } else if (file.size < 200000) {
      const reader = new FileReader();
      reader.onload = () => {
        attachedContext = { path: file.name, content: String(reader.result || '') };
        renderAttachedBar();
      };
      reader.readAsText(file);
    }
  }
}

function renderAttachedBar() {
  const bar = document.getElementById('attachedContextBar');
  if (!bar) return;
  if (!attachedContext && !attachedImages.length) {
    bar.style.display = 'none';
    updateContextMeter();
    return;
  }
  bar.style.display = 'flex';
  const parts = [];
  if (attachedContext) parts.push(`<span>File: <b>${escapeHtml(attachedContext.path)}</b></span>`);
  if (attachedImages.length) parts.push(`<span>Images: <b>${attachedImages.length}</b></span>`);
  bar.innerHTML = parts.join(' · ') + ` <button class="btn-sm btn-ghost" onclick="clearAttachment()">Remove</button>`;
  updateContextMeter();
}

async function runMinionsHybrid() {
  const ws = document.getElementById('chatWorkspace')?.value;
  if (!ws) return toast('Choose a project folder first (+ Choose Folder).', 'err');
  const goal = (document.getElementById('chatInput')?.value || '').trim() || 'Summarize the architecture, key modules, and test coverage of this codebase.';
  document.getElementById('chatInput').value = '';
  const log = document.getElementById('chatLog');
  if (chatHistory.length === 0) log.innerHTML = '';
  log.insertAdjacentHTML('beforeend', `<div class="msg user"><div class="msg-head"><span>You · MinionS Hybrid</span><span>Frontier Plan + Local Mesh</span></div>${escapeHtml(goal)}</div>`);
  const card = document.createElement('div');
  card.className = 'msg assistant';
  card.innerHTML = `<div class="msg-head"><span>MinionS Hybrid</span><span>Decomposing &amp; fanning out to local GPUs...</span></div><div class="msg-body"><span class="meta">Raw files stay local. Running parallel worker subtasks...</span></div>`;
  log.appendChild(card);
  log.scrollTop = log.scrollHeight;

  activeRequestController = new AbortController();
  setStreamingState(true);
  try {
    const selectedModel = document.getElementById('chatModel')?.value || null;
    const r = await fetch('/api/mesh/minions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: activeRequestController.signal,
      body: JSON.stringify({ workspace: ws, goal, planner_model: selectedModel })
    });
    if (!r.ok) {
      card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(await r.text())}</span>`;
      return;
    }
    const d = await r.json();
    card.querySelector('.msg-head').innerHTML = `<span>MinionS Hybrid · Planner: ${escapeHtml(d.planner)}</span><span>${d.wall_seconds}s · ${d.aggregate_tok_s} tok/s</span>`;
    const subHtml = (d.subtasks || []).map(s =>
      `<details style="margin-top:6px;padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;">
        <summary class="meta" style="cursor:pointer;"><b>${escapeHtml(s.node)}</b>: ${escapeHtml(s.subtask)} (${s.wall_seconds}s)</summary>
        <div style="margin-top:6px;">${renderMarkdown(s.answer || s.error || '')}</div>
      </details>`
    ).join('');
    const html = `${renderMarkdown(d.synthesis || '')}${subHtml}`;
    card.querySelector('.msg-body').innerHTML = html;
    chatHistory.push({ role: 'user', content: goal }, { role: 'assistant', content: d.synthesis || '', richHtml: html, label: 'MinionS Hybrid', meta: `${d.wall_seconds}s` });
    saveCurrentSession();
    toast(`MinionS finished in ${d.wall_seconds}s (${d.aggregate_tok_s} tok/s).`);
  } catch (e) {
    card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(String(e))}</span>`;
  } finally {
    activeRequestController = null;
    setStreamingState(false);
  }
  log.scrollTop = log.scrollHeight;
}

async function runBestOfN() {
  const ws = document.getElementById('chatWorkspace')?.value;
  if (!ws) return toast('Choose a project folder first (+ Choose Folder).', 'err');
  const goal = (document.getElementById('chatInput')?.value || '').trim();
  if (!goal) return toast('Type a coding/fix goal in the input box first.', 'err');
  document.getElementById('chatInput').value = '';
  const model = document.getElementById('chatModel')?.value || 'coder-fast';
  const log = document.getElementById('chatLog');
  if (chatHistory.length === 0) log.innerHTML = '';
  log.insertAdjacentHTML('beforeend', `<div class="msg user"><div class="msg-head"><span>You · Best-of-N Sandbox</span><span>2 Parallel Candidates</span></div>${escapeHtml(goal)}</div>`);
  const card = document.createElement('div');
  card.className = 'msg assistant';
  card.innerHTML = `<div class="msg-head"><span>Best-of-N Verified Patch</span><span>Running 2 isolated Zone 3 sandboxes...</span></div><div class="msg-body"><span class="meta">Testing candidates in parallel...</span></div>`;
  log.appendChild(card);
  log.scrollTop = log.scrollHeight;

  activeRequestController = new AbortController();
  setStreamingState(true);
  try {
    const r = await fetch('/api/agent/best-of-n', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: activeRequestController.signal,
      body: JSON.stringify({ workspace: ws, goal, model, n: 2, max_steps: 6 })
    });
    if (!r.ok) {
      card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(await r.text())}</span>`;
      return;
    }
    const d = await r.json();
    const candHtml = (d.candidates || []).map(c =>
      `<div class="meta" style="margin-top:4px;">Candidate #${c.index + 1} (${escapeHtml(c.routed_node || '')}): <b>${c.passed ? 'PASSED' : 'FAILED/NO EDITS'}</b> · ${c.edits_count || 0} edit(s)</div>`
    ).join('');
    let editsHtml = '';
    if (d.winner && (d.winner.proposed_edits || []).length) {
      editsHtml = d.winner.proposed_edits.map(e => {
        const b64 = btoa(unescape(encodeURIComponent(e.content)));
        const escWs = ws.replace(/'/g, "\\'");
        const escRel = e.relative_path.replace(/'/g, "\\'");
        return `<div style="padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;margin-top:6px;"><div class="row" style="margin:0;"><code>${escapeHtml(e.relative_path)}</code><button class="btn-sm btn-primary" onclick="applyProposedEdit('${escWs}','${escRel}','${b64}')">Apply Winner to Zone 1</button></div></div>`;
      }).join('');
    }
    const summaryTxt = d.winner ? d.winner.summary : 'No candidate passed verification cleanly.';
    const html = `${renderMarkdown(summaryTxt)}${candHtml}${editsHtml}`;
    card.querySelector('.msg-head').innerHTML = `<span>Best-of-N Sandbox</span><span>${d.wall_seconds}s · Winner: ${d.winner_index != null ? '#' + (d.winner_index + 1) : 'None'}</span>`;
    card.querySelector('.msg-body').innerHTML = html;
    chatHistory.push({ role: 'user', content: goal }, { role: 'assistant', content: summaryTxt, richHtml: html, label: 'Best-of-N Sandbox', meta: `${d.wall_seconds}s` });
    saveCurrentSession();
  } catch (e) {
    card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(String(e))}</span>`;
  } finally {
    activeRequestController = null;
    setStreamingState(false);
  }
  log.scrollTop = log.scrollHeight;
}

const CREATE_INTENT_RE = /\b(create|build|make|scaffold|generate|implement|refactor|fix|set up|setup|write\s+(a|an|the)?\s*(script|file|app|game|server|test|page|component|module|api|bot|cli|site|website|project)|run\s+tests)\b/i;
const DEEP_REVIEW_RE = /\b(review all|audit|deep review|understand the code|codebase review|inspect all|full review)\b/i;
const AMBIGUOUS_RE = /^(improve this|make it better|fix this|fix it|check this|help|optimize this|clean this up|update this)$/i;

function checkAgentSuggestion() {
  const val = (document.getElementById('chatInput')?.value || '').trim();
  const agentBanner = document.getElementById('agentSuggestBanner');
  if (agentBanner) {
    const showAgent = chatMode === 'chat' && !agentSuggestDismissed && val.length >= 12 && CREATE_INTENT_RE.test(val) && !DEEP_REVIEW_RE.test(val);
    agentBanner.style.display = showAgent ? 'flex' : 'none';
  }
  const reviewBanner = document.getElementById('deepReviewSuggestBanner');
  if (reviewBanner) {
    const hasWs = !!(document.getElementById('chatWorkspace')?.value);
    reviewBanner.style.display = hasWs && DEEP_REVIEW_RE.test(val) ? 'flex' : 'none';
  }
  const clarifyBanner = document.getElementById('clarifyBanner');
  if (clarifyBanner) {
    clarifyBanner.style.display = AMBIGUOUS_RE.test(val) ? 'flex' : 'none';
  }
}

function applyClarify(prefix) {
  const input = document.getElementById('chatInput');
  if (!input) return;
  input.value = prefix + input.value.trim();
  document.getElementById('clarifyBanner').style.display = 'none';
  input.focus();
}

async function runMeshDeepReview() {
  const ws = document.getElementById('chatWorkspace')?.value;
  if (!ws) {
    toast('Choose a project folder first (+ Choose Folder in top bar).', 'err');
    return;
  }
  const focus = (document.getElementById('chatInput')?.value || '').trim();
  const rb = document.getElementById('deepReviewSuggestBanner');
  if (rb) rb.style.display = 'none';
  const log = document.getElementById('chatLog');
  if (chatHistory.length === 0) log.innerHTML = '';
  log.insertAdjacentHTML('beforeend', `<div class="msg user"><div class="msg-head"><span>You · Mesh Deep Review</span><span>3 Parallel Lenses</span></div>${escapeHtml(focus || 'Run 3-lens parallel deep review on ' + ws)}</div>`);
  const card = document.createElement('div');
  card.className = 'msg assistant';
  card.innerHTML = `<div class="msg-head"><span>Mesh Deep Review</span><span>Fanning out 3 lenses across idle GPUs...</span></div><div class="msg-body"><span class="meta">Running Product/UX, Architecture/Security, and Code/Tests lenses in parallel + Synthesizer merge...</span></div>`;
  log.appendChild(card);
  log.scrollTop = log.scrollHeight;

  activeRequestController = new AbortController();
  setStreamingState(true);
  try {
    const selectedModel = document.getElementById('chatModel')?.value || null;
    const r = await fetch('/api/mesh/deep-review', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: activeRequestController.signal,
      body: JSON.stringify({ workspace: ws, focus: focus || null, model: selectedModel })
    });
    if (!r.ok) {
      card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(await r.text())}</span>`;
      return;
    }
    const d = await r.json();
    const workersMeta = (d.workers_used || []).map(w => `${w.node} (${w.tasks_completed} lens · ${w.avg_tok_s} tok/s)`).join(' + ');
    card.querySelector('.msg-head').innerHTML = `<span>Mesh Deep Review · ${escapeHtml(workersMeta)}</span><span>${d.wall_seconds}s · ${d.aggregate_tok_s} tok/s</span>`;
    const lensesHtml = (d.lenses || []).map(l =>
      `<details style="margin-top:8px;padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;">
        <summary class="meta" style="cursor:pointer;"><b>${escapeHtml(l.title)}</b> → ${escapeHtml(l.node)} (${l.wall_seconds}s · ${l.completion_tokens} tok)</summary>
        <div style="margin-top:6px;">${renderMarkdown(l.content || l.error || '')}</div>
      </details>`
    ).join('');
    card.querySelector('.msg-body').innerHTML = `${renderMarkdown(d.synthesis || 'Review completed.')}${lensesHtml}`;
    toast(`Mesh Deep Review complete in ${d.wall_seconds}s (${d.aggregate_tok_s} tok/s).`);
  } catch (e) {
    if (e && e.name === 'AbortError') {
      card.querySelector('.msg-body').insertAdjacentHTML('beforeend', `<div class="meta" style="margin-top:6px;color:var(--amber);">Stopped by user.</div>`);
    } else {
      card.querySelector('.msg-body').innerHTML = `<span style="color:var(--red)">${escapeHtml(String(e))}</span>`;
    }
  } finally {
    activeRequestController = null;
    setStreamingState(false);
  }
  log.scrollTop = log.scrollHeight;
}

function dismissAgentSuggest() {
  agentSuggestDismissed = true;
  const banner = document.getElementById('agentSuggestBanner');
  if (banner) banner.style.display = 'none';
}

function switchToAgentFromBanner() {
  setChatMode('agent');
  const banner = document.getElementById('agentSuggestBanner');
  if (banner) banner.style.display = 'none';
  if (!document.getElementById('chatWorkspace')?.value) {
    toast('Now choose a project folder on the top right before sending.', 'ok');
  } else {
    toast('Switched to Autonomous Agent mode.');
  }
  document.getElementById('chatInput')?.focus();
}

function toast(msg, kind = 'ok') {
  const stack = document.getElementById('toastStack');
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

function switchView(id, btn) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('view-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (id !== 'chat') refresh(true);
}

function setChatMode(mode) {
  chatMode = mode;
  document.getElementById('modeChatBtn').classList.toggle('active', mode === 'chat');
  document.getElementById('modeAgentBtn').classList.toggle('active', mode === 'agent');
  const permSel = document.getElementById('agentPermissionMode');
  if (permSel) permSel.style.display = mode === 'agent' ? '' : 'none';
  if (mode === 'agent') {
    const b = document.getElementById('agentSuggestBanner');
    if (b) b.style.display = 'none';
  } else {
    agentSuggestDismissed = false;
    checkAgentSuggestion();
  }
  updateChatReadiness();
}

function switchInspectorTab(id, btn) {
  document.querySelectorAll('.ins-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.ins-tab').forEach(b => b.classList.remove('active'));
  document.getElementById('ins-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
  if (id === 'diff') refreshInspectorDiff();
}

function toggleInspector() {
  document.getElementById('workspaceInspector').classList.toggle('hidden');
}

function fmtBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  if (b < 1073741824) return (b / 1048576).toFixed(1) + ' MB';
  return (b / 1073741824).toFixed(2) + ' GB';
}

function escapeHtml(s) {
  return (s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderMarkdown(md, idPrefix) {
  const pfx = idPrefix || ('cb_' + (++renderSeq));
  let blockIdx = 0;
  const parts = (md || '').split(/```/g);
  return parts.map((p, idx) => {
    if (idx % 2 === 1) {
      const nl = p.indexOf('\n');
      const code = nl >= 0 ? p.slice(nl + 1) : p;
      const cid = `${pfx}_${blockIdx++}`;
      return `<div class="code-block-wrap">
        <div style="position:absolute;top:6px;right:6px;display:flex;gap:5px;">
          <button class="btn-sm" onclick="copyEl('${cid}')">Copy</button>
          <button class="btn-sm btn-primary" onclick="openApplyModal('${cid}')">Apply to File</button>
        </div>
        <pre id="${cid}" class="code-box">${escapeHtml(code)}</pre>
      </div>`;
    }
    const formatInline = (line) => escapeHtml(line)
      // Hide noisy local file:/// URIs as clean filename pills; keep http(s) clickable
      .replace(/\[([^\]]+)\]\((file:\/\/\/[^)]+)\)/g, '<code title="$2">$1</code>')
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;">$1</a>')
      .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
      .replace(/\*([^*]+)\*/g, '<i>$1</i>')
      .replace(/`([^`]+)`/g, '<code>$1</code>');

    const lines = p.split('\n');
    const out = [];
    let inList = false;
    let i = 0;
    while (i < lines.length) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();
      if (trimmed.startsWith('|') && trimmed.endsWith('|') && i + 1 < lines.length && /^\|[\s:|\-]+\|$/.test(lines[i + 1].trim())) {
        if (inList) { out.push('</ul>'); inList = false; }
        const parseRow = (r) => r.trim().slice(1, -1).split('|').map(c => formatInline(c.trim()));
        const headers = parseRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith('|') && lines[i].trim().endsWith('|')) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        out.push(`<table class="md-table"><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }
      if (/^---+$/.test(trimmed)) {
        if (inList) { out.push('</ul>'); inList = false; }
        out.push('<hr style="border:none;border-top:1px solid var(--border);margin:8px 0;"/>');
      } else if (trimmed.startsWith('### ')) {
        if (inList) { out.push('</ul>'); inList = false; }
        out.push(`<div style="font-weight:700;font-size:13.5px;margin:10px 0 4px;">${formatInline(trimmed.slice(4))}</div>`);
      } else if (trimmed.startsWith('## ')) {
        if (inList) { out.push('</ul>'); inList = false; }
        out.push(`<div style="font-weight:700;font-size:14.5px;margin:12px 0 5px;">${formatInline(trimmed.slice(3))}</div>`);
      } else if (trimmed.startsWith('# ')) {
        if (inList) { out.push('</ul>'); inList = false; }
        out.push(`<div style="font-weight:700;font-size:15.5px;margin:12px 0 6px;">${formatInline(trimmed.slice(2))}</div>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (!inList) { out.push('<ul style="margin:4px 0 6px 18px;padding:0;">'); inList = true; }
        out.push(`<li style="margin:2px 0;">${formatInline(trimmed.replace(/^[-*]\s+/, ''))}</li>`);
      } else if (/^\d+\.\s+/.test(trimmed)) {
        if (!inList) { out.push('<ul style="margin:4px 0 6px 18px;padding:0;list-style:decimal;">'); inList = true; }
        out.push(`<li style="margin:2px 0;">${formatInline(trimmed.replace(/^\d+\.\s+/, ''))}</li>`);
      } else {
        if (inList) { out.push('</ul>'); inList = false; }
        out.push(trimmed ? `<div style="margin:3px 0;">${formatInline(rawLine)}</div>` : '<div style="height:6px;"></div>');
      }
      i++;
    }
    if (inList) out.push('</ul>');
    return out.join('');
  }).join('');
}

function openApplyModal(cid) {
  const ws = document.getElementById('chatWorkspace').value;
  if (!ws) {
    toast('Choose a project folder first (+ Choose Folder in top bar).', 'err');
    return;
  }
  pendingApplyCodeId = cid;
  document.getElementById('applyRelPath').value = currentPreviewFile ? currentPreviewFile.path : '';
  document.getElementById('applyTestCmd').value = '';
  document.getElementById('applyModal').style.display = 'flex';
  document.getElementById('applyRelPath').focus();
}

function closeApplyModal() {
  pendingApplyCodeId = null;
  document.getElementById('applyModal').style.display = 'none';
}

async function confirmApplyModal() {
  const ws = document.getElementById('chatWorkspace').value;
  const rel = document.getElementById('applyRelPath').value.trim();
  const testCmd = document.getElementById('applyTestCmd').value.trim() || null;
  const el = document.getElementById(pendingApplyCodeId);
  if (!ws || !rel || !el) return toast('Enter a target relative file path.', 'err');

  closeApplyModal();
  toast(testCmd ? 'Verifying in Zone 3 sandbox...' : 'Applying changes...');
  const r = await fetch('/api/workspace/apply', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      workspace: ws,
      relative_path: rel,
      content: el.textContent || '',
      test_command: testCmd
    })
  });
  if (!r.ok) return toast('Apply failed: ' + await r.text(), 'err');
  const res = await r.json();
  if (!res.applied) {
    toast(`Pre-flight Zone 3 test failed (exit ${res.exit_code}). Zone 1 untouched.`, 'err');
    return;
  }
  await loadWorkspaceInspector();
  await refreshInspectorDiff();
  toast(`Applied to ${res.relative_path}!`);
}

async function installEngine() {
  toast('Starting llama.cpp auto-install into Zone 2...');
  const r = await fetch('/api/engine/install', { method: 'POST' });
  if (!r.ok) toast('Install failed: ' + await r.text(), 'err');
  await refresh();
}

function copyEl(id) {
  const el = document.getElementById(id);
  if (!el) return;
  navigator.clipboard.writeText(el.textContent || '');
  toast('Copied to clipboard');
}

function computeFitBadge(sizeGb) {
  const idleNodes = latestPeers.filter(n => n.status === 'IDLE');
  const needed = sizeGb * 1.15;
  const single = idleNodes.find(n => (n.gpus || []).some(g => g.free_vram_gb >= needed));
  if (single) return `<span class="badge FIT">Fastest on ${escapeHtml(single.name)}</span>`;
  const totalIdle = idleNodes.reduce((sum, n) => sum + (n.gpus || []).reduce((s, g) => s + g.free_vram_gb, 0), 0);
  if (totalIdle >= needed) return `<span class="badge POOL">Pool Recommended (${totalIdle.toFixed(0)}GB idle)</span>`;
  return `<span class="badge BIG">Exceeds idle VRAM</span>`;
}

function modelNeedsPool(sizeGb) {
  const idleNodes = latestPeers.filter(n => n.status === 'IDLE');
  const needed = sizeGb * 1.15;
  return !idleNodes.some(n => (n.gpus || []).some(g => g.free_vram_gb >= needed));
}

function getLocalCliAdapters() {
  const adapters = new Set();
  for (const n of latestPeers) {
    for (const c of (n.cli_adapters || [])) adapters.add(c);
  }
  return adapters;
}

function getReadyLlmNode() {
  return latestPeers.find(n => n.status === 'IDLE' && n.llm_reachable) || null;
}

function selectBackend(val) {
  document.getElementById('chatModel').value = val;
  updateChatReadiness();
}

function goToModelHub() {
  const btn = document.querySelector('.nav-item[data-view="models"]');
  switchView('models', btn);
}

function populateDynamicBackends(agentsData) {
  const sel = document.getElementById('chatModel');
  const prev = sel.value;
  const caps = (agentsData && agentsData.local_capabilities) || ['coder-fast'];
  const agents = (agentsData && agentsData.agents) || [];
  const servers = (agentsData && agentsData.discovered_servers) || [];
  latestDetectedAgents = agents;
  latestDiscoveredServers = servers;

  const runnableAgents = agents.filter(a => a.runnable_via_chat);
  let html = `<optgroup label="Smart Auto-Routing (Zero Reload Cost)">
    <option value="auto">Auto (Best for Task · Loaded First)</option>
  </optgroup>`;

  const liveModels = [];
  for (const s of servers) {
    for (const m of (s.models || [])) {
      liveModels.push({ val: `${s.id}::${m}`, label: `${s.label} · ${m} (${s.node})` });
    }
  }
  if (liveModels.length) {
    html += `<optgroup label="Live Local &amp; Mesh Runtimes (Unsloth / LM Studio / Ollama)">`;
    for (const lm of liveModels) {
      html += `<option value="${escapeHtml(lm.val)}">${escapeHtml(lm.label)}</option>`;
    }
    html += `</optgroup>`;
  }

  html += `<optgroup label="Local GPU Smart Routing">`;
  for (const c of caps) {
    html += `<option value="${escapeHtml(c)}">Local GPU · ${escapeHtml(c)}</option>`;
  }
  html += `</optgroup>`;

  if (runnableAgents.length) {
    html += `<optgroup label="Installed Frontier CLIs">`;
    for (const a of runnableAgents) {
      html += `<option value="${escapeHtml(a.id)}">${escapeHtml(a.label)} (${escapeHtml(a.id)})</option>`;
    }
    html += `</optgroup>`;
  }

  if (html === lastBackendsSig || document.activeElement === sel) {
    return;
  }
  lastBackendsSig = html;
  sel.innerHTML = html;
  if (Array.from(sel.options).some(o => o.value === prev)) {
    sel.value = prev;
  }
}

function isLiveRuntimeModel(modelId) {
  if (!modelId) return false;
  if (modelId.includes('::')) return true;
  return latestDiscoveredServers.some(s => (s.models || []).includes(modelId));
}

function isDetectedCliModel(modelId) {
  return latestDetectedAgents.some(a => a.id === modelId && a.runnable_via_chat);
}

function updateChatReadiness() {
  const model = document.getElementById('chatModel').value;
  const badge = document.getElementById('backendStatusBadge');
  const banner = document.getElementById('setupPromptBanner');
  const sendBtn = document.getElementById('sendBtn');
  const input = document.getElementById('chatInput');
  const readyLlm = getReadyLlmNode();
  const runnableClis = latestDetectedAgents.filter(a => a.runnable_via_chat);
  const isCli = isDetectedCliModel(model);

  if (isCli) {
    badge.className = 'badge IDLE';
    badge.textContent = chatMode === 'agent' ? `Agent Ready (${model})` : `Ready (${model})`;
    banner.style.display = 'none';
    sendBtn.disabled = false;
    input.placeholder = chatMode === 'agent'
      ? `Describe an autonomous task for ${model} (runs safely in Zone 3)...`
      : `Message ${model}... (⌘/Ctrl + Enter to send)`;
    return;
  }

  if (model === 'auto' || model === 'auto-task') {
    badge.className = 'badge IDLE';
    badge.textContent = 'Ready · Auto (Task)';
    banner.style.display = 'none';
    sendBtn.disabled = false;
    input.placeholder = 'Message locAIl — auto-picks the best loaded model for your task... (⌘/Ctrl + Enter)';
    return;
  }

  if (isLiveRuntimeModel(model)) {
    const [sid] = model.split('::');
    const srv = latestDiscoveredServers.find(s => s.id === sid) || latestDiscoveredServers[0];
    badge.className = 'badge IDLE';
    badge.textContent = srv ? `Ready · ${srv.label}` : 'Ready · Live Runtime';
    banner.style.display = 'none';
    sendBtn.disabled = false;
    input.placeholder = `Message ${model}... (⌘/Ctrl + Enter to send)`;
    return;
  }

  if (readyLlm) {
    badge.className = 'badge IDLE';
    badge.textContent = `Ready · ${readyLlm.name}`;
    banner.style.display = 'none';
    sendBtn.disabled = false;
    input.placeholder = chatMode === 'agent'
      ? `Describe an autonomous task for ${readyLlm.name} (runs safely in Zone 3)...`
      : `Message ${model} on ${readyLlm.name}... (⌘/Ctrl + Enter to send)`;
  } else {
    badge.className = 'badge BUSY';
    badge.textContent = 'No local LLM running';
    const quickButtons = [
      `<button class="btn-sm btn-primary" onclick="goToModelHub()">Download / Start Model →</button>`
    ];
    for (const a of runnableClis) {
      quickButtons.push(`<button class="btn-sm" onclick="setChatMode('chat');selectBackend('${escapeHtml(a.id)}')">Use ${escapeHtml(a.label)}</button>`);
    }
    banner.style.display = 'flex';
    banner.innerHTML = `<span><b>No local LLM is running yet.</b> Launch one in Model Hub or switch to a detected local agent:</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">${quickButtons.join('')}</div>`;
    sendBtn.disabled = true;
    input.placeholder = 'Start a local model in Model Hub or pick a detected agent above...';
  }
}

let fbCurrent = null;
let fbParent = null;
let fbSelectInChat = true;

async function pickNativeFolder(selectInChat) {
  fbSelectInChat = !!selectInChat;
  document.getElementById('folderBrowserModal').style.display = 'flex';
  await browseDir(fbCurrent || '');
}

function closeFolderBrowser() {
  toggleNewFolderInput(false);
  document.getElementById('folderBrowserModal').style.display = 'none';
}

function toggleNewFolderInput(show) {
  const row = document.getElementById('fbNewFolderRow');
  const inp = document.getElementById('fbNewFolderName');
  if (!row || !inp) return;
  row.style.display = show ? 'flex' : 'none';
  if (show) {
    inp.value = '';
    inp.focus();
  }
}

async function createNewFolder() {
  if (!fbCurrent) return;
  const inp = document.getElementById('fbNewFolderName');
  const name = (inp ? inp.value : '').trim();
  if (!name) return toast('Enter a folder name.', 'err');
  const r = await fetch('/api/fs/mkdir', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ parent: fbCurrent, name })
  });
  if (!r.ok) return toast('Could not create folder: ' + await r.text(), 'err');
  const d = await r.json();
  toggleNewFolderInput(false);
  await browseDir(d.path);
  toast((d.existed ? 'Opened existing folder: ' : 'Created folder: ') + d.name);
}

async function browseDir(path) {
  const listEl = document.getElementById('fbDirList');
  listEl.innerHTML = '<div class="meta" style="padding:8px;">Loading folders...</div>';
  try {
    const url = path ? '/api/fs/browse?path=' + encodeURIComponent(path) : '/api/fs/browse';
    const r = await fetch(url);
    if (!r.ok) {
      const errTxt = await r.text();
      listEl.innerHTML = `<div class="meta" style="color:var(--red);padding:8px;">Error (${r.status}): ${escapeHtml(errTxt || 'Make sure you restarted the latest locAIl.app daemon.')}</div>`;
      return;
    }
    const d = await r.json();
    fbCurrent = d.current;
    fbParent = d.parent;
    document.getElementById('fbCurrentPath').textContent = d.current;
    document.getElementById('fbUpBtn').disabled = !d.parent;

    const qd = d.quick_dirs || [];
    document.getElementById('fbQuickDirs').innerHTML = qd.map(q => {
      const esc = q.path.replace(/'/g, "\\'");
      return `<button class="chip" onclick="browseDir('${esc}')">${escapeHtml(q.label)}</button>`;
    }).join('');

    const dirs = d.directories || [];
    listEl.innerHTML = dirs.length
      ? dirs.map(dir => {
          const esc = dir.path.replace(/'/g, "\\'");
          return `<div class="file-row" onclick="browseDir('${esc}')"><span>${escapeHtml(dir.name)}</span><span class="meta">Open →</span></div>`;
        }).join('')
      : '<div class="meta" style="padding:8px;">No subfolders here. Click "Grant This Folder" to select this directory.</div>';
  } catch (e) {
    listEl.innerHTML = `<div class="meta" style="color:var(--red);padding:8px;">Could not reach locAIl daemon: ${escapeHtml(String(e))}</div>`;
  }
}

async function browseParentDir() {
  if (fbParent) await browseDir(fbParent);
}

async function grantBrowsedFolder() {
  if (!fbCurrent) return;
  const r = await fetch('/api/folders', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: fbCurrent })
  });
  if (!r.ok) return toast('Failed granting folder: ' + await r.text(), 'err');
  const selected = fbCurrent;
  closeFolderBrowser();
  await refresh();
  if (fbSelectInChat) {
    document.getElementById('chatWorkspace').value = selected;
    await loadWorkspaceInspector();
  }
  toast('Granted folder: ' + selected);
}

async function tryNativePickerFallback() {
  toast('Opening native OS folder dialog...');
  const r = await fetch('/api/folders/pick', { method: 'POST' });
  if (!r.ok) return toast('OS picker unavailable: ' + await r.text(), 'err');
  const data = await r.json();
  if (data.cancelled) return;
  closeFolderBrowser();
  await refresh();
  if (fbSelectInChat && data.selected) {
    document.getElementById('chatWorkspace').value = data.selected;
    await loadWorkspaceInspector();
  }
  toast('Granted folder: ' + data.selected);
}

async function refresh(forceAll = true) {
  if (!forceAll && document.hidden) return;
  if (refreshInFlight) return;
  refreshInFlight = true;
  try {
    const now = Date.now();
    const activeNonChatView = !document.getElementById('view-chat')?.classList.contains('active');
    const needSlow = forceAll || !cachedSlowState || activeNonChatView || (now - lastSlowRefreshAt >= 24000);

    const fastPromises = [
      fetch('/api/peers').then(r => r.json()),
      fetch('/api/llm/status').then(r => r.json()),
      fetch('/api/hf/downloads').then(r => r.json()),
      fetch('/api/agents').then(r => r.json())
    ];

    let peers, llm, dlData, agentsData;
    let gc, foldersData, tracesData, modelsData, eng, learnData, mcpData;

    if (needSlow) {
      const slowPromises = [
        fetch('/api/gc').then(r => r.json()),
        fetch('/api/folders').then(r => r.json()),
        fetch('/api/traces').then(r => r.json()),
        fetch('/api/peers/models').then(r => r.json()),
        fetch('/api/engine/status').then(r => r.json()),
        fetch('/api/learn/state').then(r => r.json()),
        fetch('/api/mcp/servers').then(r => r.json())
      ];
      const [fastRes, slowRes] = await Promise.all([
        Promise.all(fastPromises),
        Promise.all(slowPromises)
      ]);
      [peers, llm, dlData, agentsData] = fastRes;
      [gc, foldersData, tracesData, modelsData, eng, learnData, mcpData] = slowRes;
      cachedSlowState = { gc, foldersData, tracesData, modelsData, eng, learnData, mcpData };
      lastSlowRefreshAt = now;
    } else {
      [peers, llm, dlData, agentsData] = await Promise.all(fastPromises);
      ({ gc, foldersData, tracesData, modelsData, eng, learnData, mcpData } = cachedSlowState);
    }
    latestPeers = peers;
    populateDynamicBackends(agentsData);
    populateHfTargetNodes(peers);
    updateChatReadiness();
    renderLearnState(learnData);
    renderMcpServers(mcpData);

    const idleCount = peers.filter(n => n.status === 'IDLE').length;
    const busyCount = peers.filter(n => n.status === 'BUSY').length;
    const totalIdleGb = peers.filter(n => n.status === 'IDLE')
      .reduce((sum, n) => sum + (n.gpus || []).reduce((s, g) => s + g.free_vram_gb, 0), 0);
    document.getElementById('clusterDot').style.background = 'var(--emerald)';
    document.getElementById('clusterDot').style.boxShadow = '0 0 8px var(--emerald)';
    document.getElementById('appVersion').textContent = `v${eng.version} · MIT`;
    document.getElementById('clusterHeadline').textContent = `${idleCount}/${peers.length} IDLE` + (busyCount ? ` · ${busyCount} BUSY` : '');
    document.getElementById('clusterMeta').textContent = `${totalIdleGb.toFixed(1)} GB free VRAM/Unified`;
    document.getElementById('llmMiniStatus').textContent = llm.llm_running
      ? (llm.llm_ready ? `LLM: Ready (pid ${llm.llm_pid})` : `LLM: Loading (pid ${llm.llm_pid})`)
      : (llm.rpc_worker_running ? `RPC Worker: :${llm.rpc_worker_port}` : 'LLM: Idle');

    const poolBadge = document.getElementById('llmPoolBadge');
    const poolMeta = document.getElementById('activePoolMeta');
    const logDetails = document.getElementById('llmLogDetails');
    const logTailEl = document.getElementById('llmLogTail');
    if (llm.llm_running) {
      poolBadge.className = llm.llm_ready ? 'badge IDLE' : 'badge BUSY';
      poolBadge.textContent = llm.llm_ready ? 'Ready' : 'Loading...';
      const rpcStr = (llm.llm_rpc_peers || []).length
        ? ` · Pooled RPC: ${llm.llm_rpc_peers.join(', ')}`
        : ' · Single-node';
      poolMeta.textContent = `Model: ${llm.llm_model || 'unknown'} (pid ${llm.llm_pid}, port ${llm.llm_port})${rpcStr}`;
    } else if (llm.rpc_worker_running) {
      poolBadge.className = 'badge IDLE';
      poolBadge.textContent = 'RPC Worker';
      poolMeta.textContent = `Serving as remote GPU worker on port ${llm.rpc_worker_port} (pid ${llm.rpc_worker_pid})`;
    } else {
      poolBadge.className = 'badge OFFLINE';
      poolBadge.textContent = 'Stopped';
      poolMeta.textContent = 'No local LLM running. Launch a GGUF below or run on an idle peer.';
    }
    if (llm.llm_log_tail) {
      logDetails.style.display = 'block';
      logTailEl.textContent = llm.llm_log_tail;
    } else {
      logDetails.style.display = 'none';
    }

    const banner = document.getElementById('engineBanner');
    const ist = eng.install_state || {};
    if (!eng.llama_server_installed) {
      banner.style.display = 'block';
      if (ist.status === 'downloading' || ist.status === 'extracting') {
        banner.innerHTML = `<div class="row" style="margin:0;">
          <span><b>Installing llama.cpp (${ist.asset_name || 'fetching release'})...</b> ${ist.status} (${ist.pct || 0}%)</span>
        </div>`;
      } else {
        banner.innerHTML = `<div class="row" style="margin:0;">
          <span><b>Local inference engine (<code>llama-server</code>) not detected.</b> Auto-install official CUDA/Metal binaries into Zone 2${ist.error ? ' — ' + escapeHtml(ist.error) : ''}</span>
          <button class="btn-sm btn-primary" onclick="installEngine()">Auto-Install llama.cpp</button>
        </div>`;
      }
    } else {
      banner.style.display = 'none';
    }

    document.getElementById('openaiUrl').textContent = eng.openai_base_url;
    document.getElementById('claudeMcpCmd').textContent = `claude mcp add locail -- "${eng.exe_path}" mcp`;
    document.getElementById('mcpJsonSnippet').textContent = JSON.stringify({
      mcpServers: { locail: { command: eng.exe_path, args: ['mcp'] } }
    }, null, 2);

    document.getElementById('nodes').innerHTML = peers.map(n => {
      const gpus = (n.gpus || []).map(g => {
        const used = Math.max(0, g.total_vram_gb - g.free_vram_gb);
        const pct = g.total_vram_gb > 0 ? Math.min(100, (used / g.total_vram_gb) * 100) : 0;
        const fmts = (g.preferred_formats || ['gguf']).map(f => f.toUpperCase()).join(' / ');
        const ccTag = g.compute_capability ? `SM ${g.compute_capability} · ` : '';
        return `<div class="meta"><b>${g.name}</b> <span style="float:right;font-family:var(--mono)">${g.free_vram_gb.toFixed(1)} / ${g.total_vram_gb.toFixed(1)} GB free</span></div>
                <div class="bar"><div style="width:${pct}%"></div></div>
                <div class="meta" style="margin-top:-6px;margin-bottom:8px;">Utilization: ${g.utilization_pct}% · ${ccTag}Best: <b>${fmts}</b></div>`;
      }).join('');
      const srvs = (n.discovered_servers || []).map(s => {
        if (s.auth_required) {
          const escEp = s.endpoint.replace(/'/g, "\\'");
          return `<span class="badge BUSY">${escapeHtml(s.label)} · Auth Required</span> <button class="btn-sm" style="padding:1px 6px;font-size:11px;" onclick="setRuntimeToken('${escEp}')">Set Token</button>`;
        }
        return `<span class="badge IDLE">${escapeHtml(s.label)} (${(s.models || []).length})</span>`;
      }).join(' ');
      const apps = (n.detected_agents || []).filter(a => a.kind !== 'cli').map(a => escapeHtml(a.label)).join(', ');
      return `<div class="panel" style="margin-bottom:0">
        <div class="row" style="margin-bottom:6px">
          <strong style="font-size:15px">${n.name}</strong>
          <span class="badge ${n.status}">${n.status}</span>
        </div>
        <div class="meta" style="margin-bottom:10px;font-family:var(--mono)">${n.os}/${n.arch} · weight=${(n.priority_weight || 1).toFixed(1)} · ${n.endpoint}</div>
        ${n.status_reason ? `<div class="meta" style="color:var(--amber);margin-bottom:8px;">${n.status_reason}</div>` : ''}
        ${gpus}
        ${srvs ? `<div class="meta" style="margin-bottom:6px;">Live Runtimes: ${srvs}</div>` : ''}
        ${apps ? `<div class="meta" style="margin-bottom:6px;">Installed Apps: <b>${apps}</b></div>` : ''}
        <div class="meta" style="padding-top:8px;border-top:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <span>LLM: <b>${n.llm_reachable ? 'Ready' : 'Stopped'}</b>${n.rpc_worker_running ? ` · <span class="badge IDLE">RPC :${n.rpc_port || 50052}</span>` : ''} &nbsp;·&nbsp; CLIs: <b>${(n.cli_adapters || []).join(', ') || 'none'}</b></span>
        </div>
      </div>`;
    }).join('');

    const dls = dlData.downloads || [];
    document.getElementById('hfDownloads').innerHTML = dls.length ? dls.map(d =>
      `<div style="margin-bottom:10px;padding:10px;background:#080b10;border:1px solid var(--border);border-radius:9px;">
        <div class="row" style="margin-bottom:4px;">
          <span style="font-size:12px;"><b>${d.filename}</b> · ${d.status}</span>
          <span class="meta" style="font-family:var(--mono)">${d.pct}% · ${d.speed_mb_s} MB/s</span>
        </div>
        <div class="bar" style="margin:4px 0;"><div style="width:${d.pct}%"></div></div>
        ${d.error ? `<div class="meta" style="color:var(--red)">${d.error}</div>` : ''}
      </div>`
    ).join('') : '';

    const pm = modelsData.peers || [];
    const modelRows = pm.flatMap(p => (p.files || []).map(f => {
      const escPath = f.relative_path.replace(/'/g, "\\'");
      const needsPool = modelNeedsPool(f.size_bytes / 1073741824);
      return `<div class="row" style="padding:9px 0;border-bottom:1px solid var(--border);">
        <div>
          <b style="font-size:13px">${f.relative_path}</b>
          <div class="meta">${fmtBytes(f.size_bytes)} on ${p.node} ${computeFitBadge(f.size_bytes / 1073741824)}</div>
        </div>
        <div style="display:flex;gap:6px;">
          ${p.is_local
            ? `<button class="btn-sm ${needsPool ? '' : 'btn-primary'}" onclick="launchModel('${escPath}', false)">Run Local</button><button class="btn-sm ${needsPool ? 'btn-primary' : ''}" onclick="launchModel('${escPath}', true)">Pool GPUs</button>`
            : `<button class="btn-sm btn-primary" onclick="launchOnPeer('${p.endpoint}','${escPath}','${escapeHtml(p.node)}')">Run on ${escapeHtml(p.node)}</button><button class="btn-sm" onclick="pullModel('${p.endpoint}','${f.blake3}','${escPath}')">Pull via LAN</button>`}
        </div>
      </div>`;
    }));
    const extRows = pm.flatMap(p => (p.external_models || []).map(m => {
      const escFull = m.path.replace(/\\/g, '\\\\').replace(/'/g, "\\'");
      const fmtBadge = `<span class="badge FIT">${escapeHtml((m.format || 'gguf').toUpperCase())}</span>`;
      const actionHtml = m.runnable_via_llama && p.is_local
        ? `<button class="btn-sm btn-primary" onclick="launchModel('${escFull}', false)">Run Local</button><button class="btn-sm" onclick="launchModel('${escFull}', true)">Pool GPUs</button>`
        : `<span class="meta">${escapeHtml(m.source)} (read-only)</span>`;
      return `<div class="row" style="padding:8px 0;border-bottom:1px solid var(--border);">
        <div>
          <b style="font-size:12.5px">${escapeHtml(m.name)}</b>
          <div class="meta">${fmtBytes(m.size_bytes)} on ${escapeHtml(p.node)} · ${fmtBadge}</div>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">${actionHtml}</div>
      </div>`;
    }));
    const extSection = extRows.length
      ? `<div class="divider"></div><div class="panel-title" style="margin-bottom:6px;">Detected External Models (LM Studio / Unsloth — Read-Only)</div>${extRows.join('')}`
      : '';
    document.getElementById('peerModels').innerHTML = (modelRows.length
      ? modelRows.join('')
      : 'No cached .gguf models in Zone 4 yet. Search & download one on the left.') + extSection;

    const fl = foldersData.folders || [];
    const wsSel = document.getElementById('chatWorkspace');
    const runWsSel = document.getElementById('runWorkspace');
    const prevWs = wsSel.value;
    const prevRunWs = runWsSel.value;
    const opts = fl.map(p => {
      const shortName = p.split(/[\\/]/).filter(Boolean).pop() || p;
      return `<option value="${escapeHtml(p)}">${escapeHtml(shortName)} (${escapeHtml(p)})</option>`;
    }).join('');
    wsSel.innerHTML = `<option value="">No folder selected</option>` + opts;
    if (fl.includes(prevWs)) wsSel.value = prevWs;
    runWsSel.innerHTML = `<option value="">No workspace (empty sandbox)</option>` + opts;
    if (fl.includes(prevRunWs)) runWsSel.value = prevRunWs;

    document.getElementById('folders').innerHTML = fl.length
      ? fl.map(p => {
          const esc = p.replace(/'/g, "\\'");
          return `<span class="pill">${escapeHtml(p)} <button class="btn-sm btn-ghost" onclick="removeFolder('${esc}')">✕</button></span>`;
        }).join('')
      : 'No folders granted yet. Click "+ Choose Folder..." above.';

    document.getElementById('gcCards').innerHTML = `
      <div class="stat-box"><div class="meta">Zone 1 · Code &amp; Data</div><div class="stat-val" style="color:var(--emerald)">Protected</div></div>
      <div class="stat-box"><div class="meta">Zone 3 · Sandboxes</div><div class="stat-val">${gc.sandboxes_count} (${fmtBytes(gc.sandboxes_bytes)})</div></div>
      <div class="stat-box"><div class="meta">Zone 3 · Failure Traces</div><div class="stat-val">${gc.traces_count} (${fmtBytes(gc.traces_bytes)})</div></div>
      <div class="stat-box"><div class="meta">Zone 4 · Model Cache</div><div class="stat-val">${gc.models_count} (${fmtBytes(gc.models_bytes)})</div></div>
    `;

    const tr = tracesData.traces || [];
    document.getElementById('traces').innerHTML = tr.length
      ? tr.map(t => `<details style="margin-bottom:8px;"><summary class="meta" style="cursor:pointer;">${escapeHtml(t.name)}</summary><pre class="code-box" style="margin-top:6px;">${escapeHtml(t.preview)}</pre></details>`).join('')
      : 'No failed test traces stored.';
  } catch (e) {
    document.getElementById('clusterHeadline').textContent = 'Daemon Offline';
    document.getElementById('clusterMeta').textContent = 'Relaunch locAIl.app to reconnect';
    document.getElementById('clusterDot').style.background = '#ef4444';
    document.getElementById('clusterDot').style.boxShadow = '0 0 8px #ef4444';
  } finally {
    refreshInFlight = false;
  }
}

async function loadWorkspaceInspector() {
  const ws = document.getElementById('chatWorkspace').value;
  const treeEl = document.getElementById('fileTree');
  document.getElementById('filePreviewWrap').style.display = 'none';
  if (!ws) {
    treeEl.innerHTML = `<div class="empty-ins"><p class="meta">No folder selected yet.</p><button class="btn-sm btn-primary" onclick="pickNativeFolder(true)">+ Choose Folder</button></div>`;
    return;
  }
  treeEl.textContent = 'Loading files...';
  const r = await fetch('/api/workspace/tree?workspace=' + encodeURIComponent(ws));
  if (!r.ok) { treeEl.textContent = await r.text(); return; }
  const data = await r.json();
  latestWorkspaceFiles = data.files || [];
  treeEl.innerHTML = latestWorkspaceFiles.map(f => {
    const esc = f.path.replace(/'/g, "\\'");
    return `<div class="file-row" onclick="previewFile('${esc}')"><span>${escapeHtml(f.path)}</span><span class="meta">${fmtBytes(f.size)}</span></div>`;
  }).join('') || 'Empty folder.';
}

async function previewFile(rel) {
  const ws = document.getElementById('chatWorkspace').value;
  if (!ws) return;
  const r = await fetch('/api/workspace/file?workspace=' + encodeURIComponent(ws) + '&rel=' + encodeURIComponent(rel));
  if (!r.ok) return;
  const data = await r.json();
  currentPreviewFile = data;
  document.getElementById('filePreviewName').textContent = data.path;
  document.getElementById('filePreviewCode').textContent = data.content;
  document.getElementById('filePreviewWrap').style.display = 'block';
}

function attachCurrentFile() {
  if (!currentPreviewFile) return;
  attachedContext = currentPreviewFile;
  renderAttachedBar();
  toast('Attached ' + attachedContext.path);
}

function clearAttachment() {
  attachedContext = null;
  attachedImages = [];
  renderAttachedBar();
}

async function setRuntimeToken(endpoint) {
  const token = prompt(`Enter Bearer API token for ${endpoint}:`);
  if (token == null) return;
  const r = await fetch('/api/runtimes/token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key: endpoint, token: token.trim() })
  });
  if (!r.ok) return toast('Failed saving token: ' + await r.text(), 'err');
  toast('Saved runtime Bearer token. Probing workers...');
  await refresh();
}

async function refreshInspectorDiff() {
  const ws = document.getElementById('chatWorkspace').value;
  const box = document.getElementById('inspectorDiffOut');
  if (!ws) { box.textContent = 'Select a folder first.'; return; }
  box.textContent = 'Loading git diff...';
  const r = await fetch('/api/worktree/diff', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace: ws })
  });
  const d = await r.json();
  box.textContent = (d.status || '(clean working tree)') + '\n\n' + (d.diff || '');
}

function usePrompt(text) {
  document.getElementById('chatInput').value = text;
  document.getElementById('chatInput').focus();
}

async function shutdownDaemon() {
  if (!confirm('Stop the locAIl background daemon and release local VRAM?')) return;
  try {
    await fetch('/api/shutdown', { method: 'POST' });
  } catch {}
  document.getElementById('clusterHeadline').textContent = 'Daemon Stopped';
  document.getElementById('clusterMeta').textContent = 'Relaunch locAIl.app to restart';
  document.getElementById('clusterDot').style.background = '#ef4444';
  document.getElementById('clusterDot').style.boxShadow = '0 0 8px #ef4444';
  toast('locAIl daemon stopped. You can close this tab or relaunch locAIl.app.', 'ok');
}

async function applyProposedEdit(ws, rel, contentB64) {
  const content = decodeURIComponent(escape(atob(contentB64)));
  const r = await fetch('/api/workspace/apply', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ workspace: ws, relative_path: rel, content })
  });
  if (!r.ok) return toast('Apply failed: ' + await r.text(), 'err');
  await loadWorkspaceInspector();
  await refreshInspectorDiff();
  toast('Applied verified edit to ' + rel);
}

async function sendMessage() {
  const sendBtn = document.getElementById('sendBtn');
  if (sendBtn && sendBtn.disabled) {
    updateChatReadiness();
    return;
  }
  const input = document.getElementById('chatInput');
  let raw = input.value.trim();
  if (!raw) return;

  // Handle slash commands cleanly in composer
  if (raw.startsWith('/')) {
    const [cmd, ...restParts] = raw.split(/\s+/);
    const arg = restParts.join(' ').trim();
    const c = cmd.toLowerCase();
    if (c === '/clear') {
      input.value = '';
      clearChat();
      toast('Cleared chat.');
      return;
    }
    if (c === '/compact') {
      input.value = '';
      compactChatHistory();
      return;
    }
    if (c === '/review') {
      input.value = arg;
      await runMeshDeepReview();
      input.value = '';
      return;
    }
    if (c === '/plan') {
      raw = arg ? `Propose a plan with options and tradeoffs before editing: ${arg}` : 'Propose a plan with options and tradeoffs for this workspace.';
    } else if (c === '/help') {
      input.value = '';
      toast('Slash commands: /review [focus], /plan <goal>, /compact, /clear', 'ok');
      return;
    }
  }

  input.value = '';
  const sb = document.getElementById('agentSuggestBanner');
  if (sb) sb.style.display = 'none';
  const model = document.getElementById('chatModel').value;
  const activeWorkspace = document.getElementById('chatWorkspace').value || null;

  if (chatMode === 'agent') {
    if (!activeWorkspace) {
      toast('Choose a project folder first before running Autonomous Agent.', 'err');
      return;
    }
    const permMode = document.getElementById('agentPermissionMode')?.value || 'sandbox';
    const permLabel = permMode === 'direct' ? 'Direct Edit' : (permMode === 'auto_apply_verified' ? 'Auto-Apply Verified' : 'Sandbox & Review');
    const log = document.getElementById('chatLog');
    if (chatHistory.length === 0) log.innerHTML = '';
    log.insertAdjacentHTML('beforeend', `<div class="msg user"><div class="msg-head"><span>You · Autonomous Goal (${escapeHtml(permLabel)})</span><span>${model}</span></div>${escapeHtml(raw)}</div>`);
    const agentEl = document.createElement('div');
    agentEl.className = 'msg assistant';
    agentEl.innerHTML = `<div class="msg-head"><span>Autonomous Agent (${escapeHtml(permLabel)})</span><span>Streaming tool loop...</span></div><div class="msg-body"><div class="agent-summary meta">Initializing Zone 3 sandbox and planning steps...</div><div class="agent-steps"></div></div>`;
    log.appendChild(agentEl);
    log.scrollTop = log.scrollHeight;

    const summaryEl = agentEl.querySelector('.agent-summary');
    const stepsEl = agentEl.querySelector('.agent-steps');
    const headEl = agentEl.querySelector('.msg-head');
    const bodyEl = agentEl.querySelector('.msg-body');

    const renderStepHtml = (s) =>
      `<details style="margin:6px 0;"><summary class="meta" style="cursor:pointer;"><b>Step ${s.step}:</b> <code>${escapeHtml(s.tool)}</code> ${escapeHtml(JSON.stringify(s.args))}</summary><pre class="code-box" style="margin-top:4px;">${escapeHtml(s.output_preview)}</pre></details>`;

    activeRunId = 'run-' + Date.now().toString(36);
    activeRequestController = new AbortController();
    setStreamingState(true);
    try {
      const gen = getGenSettings();
      const resp = await fetch('/api/agent/run-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: activeRequestController.signal,
        body: JSON.stringify({
          goal: raw,
          workspace: activeWorkspace,
          model,
          max_steps: 6,
          auto_escalate_frontier: false,
          permission_mode: permMode,
          run_id: activeRunId,
          test_gated_escalate: gen.test_gated_escalate
        })
      });
      if (!resp.ok) {
        bodyEl.innerHTML = `<span style="color:var(--red)">${escapeHtml(await resp.text())}</span>`;
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let res = null;
      let errMsg = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const payloadStr = trimmed.slice(5).trim();
          if (!payloadStr || payloadStr === '[DONE]') continue;
          let evt;
          try { evt = JSON.parse(payloadStr); } catch { continue; }
          if (evt.event === 'start') {
            headEl.innerHTML = `<span>Autonomous Agent · ${escapeHtml(evt.routed_node || model)} (${escapeHtml(permLabel)})</span><span>Running...</span>`;
          } else if (evt.event === 'step' && evt.step) {
            stepsEl.insertAdjacentHTML('beforeend', renderStepHtml(evt.step));
            summaryEl.textContent = `Running step ${evt.step.step}: ${evt.step.tool}...`;
            log.scrollTop = log.scrollHeight;
          } else if (evt.event === 'done') {
            res = evt.result;
          } else if (evt.event === 'error') {
            errMsg = evt.error || 'Agent run failed';
          }
        }
      }

      if (errMsg) {
        bodyEl.innerHTML = `<span style="color:var(--red)">${escapeHtml(errMsg)}</span>`;
        return;
      }
      if (!res) {
        bodyEl.innerHTML = `<span style="color:var(--red)">Agent stream ended without a final result.</span>`;
        return;
      }

      const stepsHtml = (res.steps || []).map(renderStepHtml).join('');
      const artifactsHtml = (res.artifacts || []).length
        ? `<div style="margin-top:10px;"><div class="meta" style="margin-bottom:6px;"><b>Captured Visual Artifacts:</b></div><div style="display:flex;gap:10px;flex-wrap:wrap;">` +
          res.artifacts.map(a => `<a href="${a.url}" target="_blank"><img src="${a.url}" alt="${escapeHtml(a.filename)}" style="max-width:260px;max-height:180px;border-radius:8px;border:1px solid var(--border);" /></a>`).join('') +
          `</div></div>`
        : '';
      const appliedBadge = res.applied_to_zone1
        ? ` <span class="badge IDLE">Applied to Zone 1</span>`
        : '';
      const undoBtn = res.checkpoint_id
        ? ` <button class="btn-sm btn-danger" onclick="undoCheckpoint('${escapeHtml(res.checkpoint_id)}')">Undo Changes</button>`
        : '';
      const editsHtml = (res.proposed_edits || []).length
        ? `<div style="margin-top:10px;"><div class="row" style="margin-bottom:6px;"><div class="meta"><b>${res.applied_to_zone1 ? 'Applied Edits' : 'Proposed Edits (Sandbox Verified)'}:</b>${appliedBadge}</div>${undoBtn}</div>` +
          res.proposed_edits.map(e => {
            const b64 = btoa(unescape(encodeURIComponent(e.content)));
            const escWs = activeWorkspace.replace(/'/g, "\\'");
            const escRel = e.relative_path.replace(/'/g, "\\'");
            const diffHtml = e.diff_preview ? `<details style="margin-top:6px;"><summary class="meta" style="cursor:pointer;">Preview Diff</summary><pre class="code-box" style="margin-top:4px;">${escapeHtml(e.diff_preview)}</pre></details>` : '';
            const actionBtn = res.applied_to_zone1
              ? `<span class="badge IDLE">Applied</span>`
              : `<button class="btn-sm btn-primary" onclick="applyProposedEdit('${escWs}','${escRel}','${b64}')">Apply to Zone 1</button>`;
            return `<div style="padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;margin-bottom:6px;"><div class="row" style="margin:0;"><code>${escapeHtml(e.relative_path)}</code>${actionBtn}</div>${diffHtml}</div>`;
          }).join('') + `</div>`
        : '';
      const escBadge = res.escalated_to ? ` · <span class="badge POOL">Escalated → ${escapeHtml(res.escalated_to)}</span>` : '';
      headEl.innerHTML = `<span>Autonomous Agent · ${escapeHtml(res.routed_node)}${escBadge}${appliedBadge}</span><span>${(res.steps || []).length} steps · Cleaned: ${res.sandbox_cleaned_up}</span>`;
      const richHtml = `${renderMarkdown(res.summary)}${stepsHtml}${artifactsHtml}${editsHtml}`;
      bodyEl.innerHTML = richHtml;
      const pB64 = btoa(unescape(encodeURIComponent(raw)));
      const rB64 = btoa(unescape(encodeURIComponent(res.summary || '')));
      agentEl.insertAdjacentHTML('beforeend',
        `<div style="margin-top:8px;display:flex;justify-content:flex-end;gap:6px;">
          ${res.checkpoint_id ? `<button class="btn-sm btn-ghost" onclick="undoCheckpoint('${escapeHtml(res.checkpoint_id)}')">Undo Checkpoint</button>` : ''}
          <button class="btn-sm btn-ghost" title="Save this Q&amp;A so your local GPUs reuse it as an example and can fine-tune (LoRA) on it later" onclick="saveGoldenFromChat('${escapeHtml(res.routed_node)}','${pB64}','${rB64}')">★ Teach Local AI (Save Fix)</button>
        </div>`
      );
      if (res.applied_to_zone1) {
        await loadWorkspaceInspector();
        await refreshInspectorDiff();
      }
      chatHistory.push({ role: 'user', content: raw }, { role: 'assistant', content: res.summary, richHtml, label: `Autonomous Agent · ${res.routed_node}`, meta: `${(res.steps || []).length} steps` });
      saveCurrentSession();
    } catch (e) {
      if (e && e.name === 'AbortError') {
        bodyEl.insertAdjacentHTML('beforeend', `<div class="meta" style="margin-top:6px;color:var(--amber);">Stopped by user.</div>`);
      } else {
        bodyEl.innerHTML = `<span style="color:var(--red)">${escapeHtml(String(e))}</span>`;
      }
    } finally {
      activeRequestController = null;
      setStreamingState(false);
    }
    log.scrollTop = log.scrollHeight;
    return;
  }

  const fullContent = attachedContext
    ? `File: ${attachedContext.path}\n\`\`\`\n${attachedContext.content}\n\`\`\`\n\n${raw}`
    : raw;
  const userContentPayload = attachedImages.length
    ? [{ type: 'text', text: fullContent }, ...attachedImages.map(im => ({ type: 'image_url', image_url: { url: im.dataUrl } }))]
    : fullContent;
  clearAttachment();

  const log = document.getElementById('chatLog');
  if (chatHistory.length === 0) log.innerHTML = '';
  const userIdx = chatHistory.length;
  chatHistory.push({ role: 'user', content: userContentPayload });
  saveCurrentSession();

  log.insertAdjacentHTML('beforeend', `<div class="msg user"><div class="msg-head"><span>You · ${escapeHtml(model)}</span><button class="btn-sm btn-ghost" onclick="editAndRerun(${userIdx})">Edit &amp; Re-run</button></div>${escapeHtml(raw)}</div>`);
  const assistantEl = document.createElement('div');
  assistantEl.className = 'msg assistant';
  assistantEl.innerHTML = `<div class="msg-head"><span>${model}</span><span class="route-meta">Routing...</span></div><div class="msg-body">...</div>`;
  log.appendChild(assistantEl);
  log.scrollTop = log.scrollHeight;

  const bodyEl = assistantEl.querySelector('.msg-body');
  const metaEl = assistantEl.querySelector('.route-meta');
  const useStream = !isDetectedCliModel(model);
  const t0 = performance.now();
  const gen = getGenSettings();
  const outboundMessages = gen.system_prompt
    ? [{ role: 'system', content: gen.system_prompt }, ...chatHistory]
    : chatHistory;

  activeRequestController = new AbortController();
  setStreamingState(true);
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: activeRequestController.signal,
      body: JSON.stringify({
        model,
        messages: outboundMessages,
        stream: useStream,
        workspace: activeWorkspace,
        temperature: gen.temperature,
        max_tokens: gen.max_tokens
      })
    });
    const routedNode = resp.headers.get('X-Locail-Node') || model;
    const distilled = resp.headers.get('X-Locail-Distilled');
    const autoloaded = resp.headers.get('X-Locail-AutoLoaded');
    const autoTask = resp.headers.get('X-Locail-Task');
    const autoIntent = resp.headers.get('X-Locail-Intent');
    const autoModel = resp.headers.get('X-Locail-AutoModel');
    metaEl.textContent = `Node: ${routedNode}`
      + (autoIntent ? ` · Intent: ${autoIntent}` : '')
      + (autoTask ? ` · Task: ${autoTask}` : '')
      + (autoModel ? ` · Model: ${autoModel}` : '')
      + (autoloaded ? ` · Auto-Loaded: ${autoloaded}` : '')
      + (distilled ? ` · Distilled: ${distilled}` : '');

    if (!resp.ok) {
      bodyEl.innerHTML = `<span style="color:var(--red)">${escapeHtml(await resp.text())}</span>`;
      return;
    }

    let finalAssistantText = '';
    if (useStream && resp.body) {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let full = '';
      let thinking = '';
      let tokenChunks = 0;
      let buf = '';

      // Create persistent DOM nodes once so clicking <details> "Reasoning..." stays open while streaming!
      bodyEl.innerHTML = '';
      const thinkDetails = document.createElement('details');
      thinkDetails.style.marginBottom = '8px';
      thinkDetails.style.display = 'none';
      const thinkSummary = document.createElement('summary');
      thinkSummary.className = 'meta';
      thinkSummary.style.cursor = 'pointer';
      thinkSummary.textContent = 'Reasoning...';
      const thinkPre = document.createElement('pre');
      thinkPre.className = 'code-box';
      thinkPre.style.marginTop = '4px';
      thinkPre.style.maxHeight = '260px';
      thinkDetails.appendChild(thinkSummary);
      thinkDetails.appendChild(thinkPre);

      const answerDiv = document.createElement('div');
      answerDiv.innerHTML = '<span class="meta">Thinking...</span>';

      bodyEl.appendChild(thinkDetails);
      bodyEl.appendChild(answerDiv);

      const streamPrefix = 'stream_' + (++renderSeq);
      let rafPending = false;
      const scheduleMarkdownRender = () => {
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(() => {
          rafPending = false;
          answerDiv.innerHTML = renderMarkdown(full, streamPrefix);
          log.scrollTop = log.scrollHeight;
        });
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6).trim();
          if (data === '[DONE]') continue;
          try {
            const parsed = JSON.parse(data);
            const rDelta = parsed.choices?.[0]?.delta?.reasoning_content || '';
            const delta = parsed.choices?.[0]?.delta?.content || '';
            if (rDelta) {
              thinking += rDelta;
              tokenChunks++;
              thinkDetails.style.display = 'block';
              thinkPre.textContent = thinking;
              thinkSummary.textContent = full
                ? `Reasoning (${thinking.length} chars)`
                : `Reasoning (${thinking.length} chars)...`;
            }
            if (delta) {
              full += delta;
              tokenChunks++;
              scheduleMarkdownRender();
            }
            if (rDelta || delta) {
              const elapsed = Math.max(0.1, (performance.now() - t0) / 1000);
              metaEl.textContent = `Node: ${routedNode} · ${(tokenChunks / elapsed).toFixed(1)} tok/s`;
            }
          } catch {}
        }
      }
      if (full) {
        answerDiv.innerHTML = renderMarkdown(full, streamPrefix);
      }
      if (!full && thinking) {
        answerDiv.innerHTML = '<span class="meta">(Stopped during reasoning — click Reasoning above to inspect.)</span>';
      }
      if (thinking) {
        thinkSummary.textContent = `Reasoning (${thinking.length} chars)`;
      }
      finalAssistantText = full || thinking;
      const totalSecs = Math.max(0.1, (performance.now() - t0) / 1000);
      const tps = tokenChunks > 0 ? ` · ${(tokenChunks / totalSecs).toFixed(1)} tok/s` : '';
      metaEl.textContent = `Node: ${routedNode}`
        + (autoloaded ? ` · Auto-Loaded` : '')
        + (distilled ? ` · Distilled: ${distilled}` : '')
        + `${tps} · ${totalSecs.toFixed(1)}s`;
      chatHistory.push({ role: 'assistant', content: full });
    } else {
      const data = await resp.json();
      const text = data.choices?.[0]?.message?.content || '';
      const rText = data.choices?.[0]?.message?.reasoning_content || '';
      finalAssistantText = text || rText || JSON.stringify(data, null, 2);
      const thinkHtml = rText
        ? `<details style="margin-bottom:8px;"><summary class="meta" style="cursor:pointer;">Reasoning (${rText.length} chars)</summary><pre class="code-box" style="margin-top:4px;max-height:260px;">${escapeHtml(rText)}</pre></details>`
        : '';
      bodyEl.innerHTML = thinkHtml + (text ? renderMarkdown(text) : (rText ? '<span class="meta">(See Reasoning above)</span>' : renderMarkdown(finalAssistantText)));
      const tps = data.timings?.predicted_per_second
        ? ` · ${data.timings.predicted_per_second.toFixed(1)} tok/s`
        : '';
      metaEl.textContent = `Node: ${routedNode}${tps} · ${((performance.now() - t0) / 1000).toFixed(1)}s`;
      chatHistory.push({ role: 'assistant', content: text });
    }

    if (finalAssistantText) {
      saveCurrentSession();
      const assistantIdx = chatHistory.length - 1;
      recordSessionTurn(model, 'chat', activeWorkspace, raw, finalAssistantText);
      const pB64 = btoa(unescape(encodeURIComponent(raw)));
      const rB64 = btoa(unescape(encodeURIComponent(finalAssistantText)));
      assistantEl.insertAdjacentHTML('beforeend',
        `<div style="margin-top:8px;display:flex;justify-content:flex-end;gap:6px;">
          <button class="btn-sm btn-ghost" onclick="copyTextB64('${rB64}')">Copy</button>
          <button class="btn-sm btn-ghost" onclick="regenerateAt(${assistantIdx})">Retry</button>
          <button class="btn-sm btn-ghost" title="Save this Q&amp;A so your local GPUs reuse it as an example and can fine-tune (LoRA) on it later" onclick="saveGoldenFromChat('${model}','${pB64}','${rB64}')">★ Teach Local AI</button>
        </div>`
      );
    }
  } catch (e) {
    if (e && e.name === 'AbortError') {
      bodyEl.insertAdjacentHTML('beforeend', `<div class="meta" style="margin-top:6px;color:var(--amber);">Stopped by user.</div>`);
    } else {
      bodyEl.innerHTML = `<span style="color:var(--red)">${escapeHtml(String(e))}</span>`;
    }
  } finally {
    activeRequestController = null;
    setStreamingState(false);
  }
  log.scrollTop = log.scrollHeight;
}

function clearChat() {
  chatHistory = [];
  renderChatHistoryFromState();
}

function populateHfTargetNodes(peers) {
  const sel = document.getElementById('hfTargetNode');
  if (!sel) return;
  const prev = sel.value;
  let html = `<option value="">Auto (Best Node)</option>`;
  for (const n of peers) {
    if (n.status === 'OFFLINE') continue;
    const g = (n.gpus || [])[0];
    const fmts = g ? (g.preferred_formats || ['gguf']).map(f => f.toUpperCase()).join('/') : 'GGUF';
    html += `<option value="${escapeHtml(n.name)}">${escapeHtml(n.name)} · ${fmts}</option>`;
  }
  html += `<option value="pool">Full GPU Pool (GGUF RPC)</option>`;
  sel.innerHTML = html;
  if (Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;

  const chosen = peers.find(n => n.name === sel.value) || peers[0];
  const hint = document.getElementById('hfHardwareHint');
  if (hint && chosen && (chosen.gpus || [])[0]) {
    const g = chosen.gpus[0];
    const fmts = (g.preferred_formats || ['gguf']).map(f => f.toUpperCase()).join(' → ');
    hint.innerHTML = `Optimizing for <b>${escapeHtml(chosen.name)}</b> (${escapeHtml(g.name)}, ${g.free_vram_gb.toFixed(1)} GB free) · Priority: <b>${fmts}</b>`;
  }
}

function onHfTargetChange() {
  populateHfTargetNodes(latestPeers);
  searchHf();
}

function setHfFormat(fmt, btn) {
  selectedHfFormat = fmt;
  document.querySelectorAll('#hfFormatPills .chip').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  searchHf();
}

function quickHf(q) { document.getElementById('hfQuery').value = q; searchHf(); }

async function searchHf() {
  const q = document.getElementById('hfQuery').value.trim();
  const targetNode = document.getElementById('hfTargetNode')?.value || '';
  const box = document.getElementById('hfResults');
  box.textContent = 'Searching Hugging Face Hub for optimal hardware formats...';
  let url = `/api/hf/search?q=${encodeURIComponent(q)}&format=${encodeURIComponent(selectedHfFormat)}`;
  if (targetNode) url += `&target_node=${encodeURIComponent(targetNode)}`;
  const r = await fetch(url);
  if (!r.ok) { box.textContent = 'Search failed: ' + await r.text(); return; }
  const data = await r.json();
  const results = data.results || [];
  if (!results.length) { box.textContent = 'No matching models found.'; return; }
  box.innerHTML = results.map(m => {
    const fmt = (m.format || 'gguf').toUpperCase();
    const escRepo = m.repo_id.replace(/'/g, "\\'");
    const filesHtml = m.is_multi_file_repo
      ? `<div class="row" style="margin-bottom:4px;font-size:12px;">
          <span>Full ${fmt} Repository (${m.total_size_gb} GB) ${computeFitBadge(m.total_size_gb)}</span>
          <button class="btn-sm btn-primary" onclick="downloadHfRepo('${escRepo}')">Download Repo</button>
        </div>`
      : (m.gguf_files || []).map(f => `
          <div class="row" style="margin-bottom:4px;font-size:12px;">
            <span>${f.filename} (${f.size_gb} GB) ${computeFitBadge(f.size_gb)}</span>
            <button class="btn-sm" onclick="downloadHf('${escRepo}','${f.filename}')">Download</button>
          </div>
        `).join('');
    return `
      <div style="margin-bottom:10px;padding:11px;background:#080b10;border:1px solid var(--border);border-radius:10px;">
        <div class="row" style="margin-bottom:6px;">
          <div>
            <strong style="font-size:13px">${escapeHtml(m.repo_id)}</strong>
            <span class="badge FIT" style="margin-left:6px;">${fmt}</span>
            <span class="meta" style="margin-left:6px;">${escapeHtml(m.hardware_match || '')}</span>
          </div>
          <span class="meta">↓ ${m.downloads.toLocaleString()}</span>
        </div>
        ${filesHtml}
      </div>
    `;
  }).join('');
}

async function downloadHfRepo(repo_id) {
  toast('Downloading ' + repo_id + ' into Zone 4...');
  await fetch('/api/hf/download-repo', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_id })
  });
  await refresh();
}

async function downloadHf(repo_id, filename) {
  toast('Downloading ' + filename + ' into Zone 4...');
  await fetch('/api/hf/download', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_id, filename })
  });
  await refresh();
}

async function launchModel(filename, pooled) {
  toast(pooled ? 'Starting GPU Pool across idle nodes...' : 'Starting local llama-server...');
  const url = pooled ? '/api/pool/start' : '/api/llm/start';
  const r = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_path: filename })
  });
  if (!r.ok) {
    toast('Launch failed: ' + await r.text(), 'err');
  } else if (pooled) {
    const data = await r.json();
    const nodes = (data.pooled_nodes || []).join(' + ');
    const skipped = (data.skipped_peers || []).map(s => `${s.node}: ${s.reason}`).join('; ');
    toast(`GPU Pool started on: ${nodes}` + (skipped ? ` (Skipped: ${skipped})` : ''));
  } else {
    toast('Local LLM started!');
  }
  await refresh();
}

async function launchOnPeer(peerEndpoint, filename, nodeName) {
  toast(`Launching ${filename} on ${nodeName}...`);
  const r = await fetch('/api/peers/launch', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ peer_endpoint: peerEndpoint, model_path: filename })
  });
  if (!r.ok) toast('Remote launch failed: ' + await r.text(), 'err');
  else toast(`Started ${filename} on ${nodeName}!`);
  await refresh();
}

async function addManualPeer() {
  const inp = document.getElementById('manualPeerUrl');
  const ep = inp.value.trim();
  if (!ep) return;
  const r = await fetch('/api/peers/add', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ endpoint: ep })
  });
  if (!r.ok) return toast(await r.text(), 'err');
  inp.value = '';
  toast('Added peer: ' + ep);
  await refresh();
}

async function startLocalFromInput() {
  const model_path = document.getElementById('modelPath').value.trim();
  if (!model_path) return toast('Enter a local .gguf path.', 'err');
  await launchModel(model_path, false);
}
async function poolFromInput() {
  const model_path = document.getElementById('modelPath').value.trim();
  if (!model_path) return toast('Enter a local .gguf path.', 'err');
  await launchModel(model_path, true);
}
async function stopLlm() { await fetch('/api/llm/stop', { method: 'POST' }); toast('Stopped local LLM.'); await refresh(); }
async function stopPool() { await fetch('/api/pool/stop', { method: 'POST' }); toast('Stopped LAN GPU pool.'); await refresh(); }
async function pullModel(peer, blake3, filename) {
  toast('Pulling ' + filename + ' over LAN...');
  const r = await fetch('/api/sync/pull-model', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ peer, blake3, filename })
  });
  if (!r.ok) toast('LAN pull failed: ' + await r.text(), 'err');
  else toast('Verified & pulled ' + filename);
  await refresh();
}

async function addFolder() {
  const path = document.getElementById('folderInput').value.trim();
  if (!path) return;
  const r = await fetch('/api/folders', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path })
  });
  if (!r.ok) return toast(await r.text(), 'err');
  document.getElementById('folderInput').value = '';
  toast('Granted folder: ' + path);
  await refresh();
}
async function removeFolder(path) {
  await fetch('/api/folders/remove', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path })
  });
  toast('Removed folder access');
  await refresh();
}
async function runEphemeralJob() {
  const mode = document.getElementById('runMode').value;
  const cmdStr = document.getElementById('runCmd').value.trim();
  if (!cmdStr) return;
  const ws = document.getElementById('runWorkspace').value || null;
  const out = document.getElementById('runOut');
  const metaRow = document.getElementById('runMetaRow');
  out.textContent = 'Running in ephemeral Zone 3 sandbox...';
  metaRow.style.display = 'none';
  const url = mode === 'remote' ? '/api/dispatch/exec' : '/api/test';
  const body = mode === 'remote'
    ? { shell_command: cmdStr, workspace: ws, prefer_remote_gpu: true }
    : { target: mode, shell_command: cmdStr, workspace: ws };
  const r = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  const res = await r.json();
  const ok = res.exit_code === 0 || res.passed === true;
  metaRow.style.display = 'flex';
  metaRow.innerHTML = `
    <span class="badge ${ok ? 'IDLE' : 'OFFLINE'}">${ok ? 'EXIT 0 (PASS)' : 'EXIT ' + res.exit_code + ' (FAIL)'}</span>
    <span class="meta">Node: <b>${res.executed_on || 'local'}</b>${res.synced_files ? ` · Synced: <b>${res.synced_files} files</b>` : ''} · Duration: <b>${res.duration_ms}ms</b> · Cleaned up: <b>${res.cleaned_up}</b></span>
  `;
  out.textContent = [res.stdout, res.stderr].filter(Boolean).join('\n--- STDERR ---\n') || '(no output)';
  await refresh();
}
async function sweepGc() {
  await fetch('/api/gc/sweep', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sweep_models: false })
  });
  toast('Swept Zone 3 caches cleanly.');
  await refresh();
}

// Learning, Coaching & Tier 1 Distillation
let latestCoachProposal = null;

async function recordSessionTurn(backend, mode, workspace, prompt, response) {
  try {
    await fetch('/api/learn/record', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 't-' + Date.now(),
        timestamp: new Date().toISOString(),
        backend,
        mode,
        workspace,
        prompt,
        response,
        verified: false
      })
    });
  } catch {}
}

async function saveGoldenFromChat(backend, promptB64, respB64) {
  const prompt = decodeURIComponent(escape(atob(promptB64)));
  const response = decodeURIComponent(escape(atob(respB64)));
  const title = prompt.slice(0, 56);
  const tags = prompt.toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 3).slice(0, 6);
  const r = await fetch('/api/learn/examples', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, tags, prompt, response, source_backend: backend })
  });
  if (r.ok) {
    toast('Saved! Your local GPUs will learn from this Q&A.');
    await refresh();
  }
}

function renderLearnState(data) {
  if (!data || !data.stats) return;
  const st = data.stats;
  document.getElementById('learnStatsGrid').innerHTML = `
    <div class="stat-box"><div class="meta">Recorded Turns</div><div class="stat-val">${st.session_turns}</div></div>
    <div class="stat-box"><div class="meta">Approved Skills</div><div class="stat-val" style="color:var(--emerald)">${st.skills_count}</div></div>
    <div class="stat-box"><div class="meta">Saved Best Q&amp;As</div><div class="stat-val">${st.golden_examples_count}</div></div>
    <div class="stat-box"><div class="meta">Tier 2 QLoRA Readiness</div><div class="stat-val">${st.golden_examples_count} / ${st.qlora_recommended_min}</div></div>
  `;

  const skills = data.skills || [];
  document.getElementById('savedSkillsList').innerHTML = skills.length
    ? skills.map(s => `
      <div style="padding:10px;background:#080b10;border:1px solid var(--border);border-radius:9px;margin-bottom:8px;">
        <div class="row" style="margin-bottom:4px;">
          <b>${escapeHtml(s.name)}</b>
          <button class="btn-sm btn-ghost" onclick="deleteSkill('${escapeHtml(s.slug)}')">Delete</button>
        </div>
        <div class="meta">${escapeHtml(s.description)}</div>
        <div class="meta" style="margin-top:4px;font-family:var(--mono)">triggers: ${escapeHtml((s.triggers || []).join(', '))}</div>
      </div>`).join('')
    : 'No skills saved yet. Click "Learn & Coach Me" after a few chats.';

  const examples = data.examples || [];
  document.getElementById('savedExamplesList').innerHTML = examples.length
    ? examples.map(e => `
      <div style="padding:10px;background:#080b10;border:1px solid var(--border);border-radius:9px;margin-bottom:8px;">
        <div class="row" style="margin-bottom:4px;">
          <b>${escapeHtml(e.title)}</b>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="badge IDLE">${escapeHtml(e.source_backend)}</span>
            <button class="btn-sm btn-ghost" onclick="deleteExample('${escapeHtml(e.id)}')">Delete</button>
          </div>
        </div>
        <div class="meta">${escapeHtml((e.prompt || '').slice(0, 140))}</div>
      </div>`).join('')
    : 'No saved answers yet. Click <b>★ Teach Local AI</b> on any great reply — your local GPUs reuse them automatically.';
}

async function runCoachAnalysis() {
  const analyzer = document.getElementById('coachAnalyzer').value;
  const panel = document.getElementById('coachProposalPanel');
  const body = document.getElementById('coachProposalBody');
  panel.style.display = 'block';
  body.innerHTML = '<div class="meta">Analyzing your local session history...</div>';
  toast('Running Learn & Coach analysis...');

  const r = await fetch('/api/learn/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ analyzer })
  });
  const res = await r.json();
  latestCoachProposal = res;

  const fbHtml = (res.productivity_feedback || []).map(f => `<li style="margin-bottom:6px;">${escapeHtml(f)}</li>`).join('');
  const skHtml = (res.proposed_skills || []).map((s, idx) => `
    <div style="padding:10px;background:#080b10;border:1px solid var(--border);border-radius:9px;margin-bottom:8px;">
      <div class="row">
        <b>Skill: ${escapeHtml(s.name)}</b>
        <button class="btn-sm btn-primary" onclick="approveProposedSkill(${idx})">Approve &amp; Save SKILL.md</button>
      </div>
      <div class="meta">${escapeHtml(s.description)}</div>
      <pre class="code-box" style="margin-top:6px;">${escapeHtml(s.body)}</pre>
    </div>`).join('');
  const exHtml = (res.proposed_examples || []).map((e, idx) => `
    <div style="padding:10px;background:#080b10;border:1px solid var(--border);border-radius:9px;margin-bottom:8px;">
      <div class="row">
        <b>Example: ${escapeHtml(e.title)}</b>
        <button class="btn-sm btn-primary" onclick="approveProposedExample(${idx})">Save to Teach Local AI</button>
      </div>
      <div class="meta">${escapeHtml((e.prompt || '').slice(0, 180))}</div>
    </div>`).join('');

  body.innerHTML = `
    <div style="font-size:13.5px;margin-bottom:10px;">${escapeHtml(res.summary || '')}</div>
    ${fbHtml ? `<div class="panel-title" style="margin-bottom:6px;">Prompting &amp; Productivity Feedback</div><ul style="margin:0 0 14px 18px;font-size:13px;color:var(--text);">${fbHtml}</ul>` : ''}
    ${skHtml ? `<div class="panel-title" style="margin-bottom:6px;">Drafted Reusable Skills</div>${skHtml}` : ''}
    ${exHtml ? `<div class="panel-title" style="margin-bottom:6px;">Suggested Best Answers (Teach Local AI)</div>${exHtml}` : ''}
  `;
}

async function approveProposedSkill(idx) {
  const s = latestCoachProposal?.proposed_skills?.[idx];
  if (!s) return;
  const r = await fetch('/api/learn/skills', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(s)
  });
  if (r.ok) { toast('Saved skill: ' + s.name); await refresh(); }
}

async function approveProposedExample(idx) {
  const e = latestCoachProposal?.proposed_examples?.[idx];
  if (!e) return;
  const r = await fetch('/api/learn/examples', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(e)
  });
  if (r.ok) { toast('Saved golden example: ' + e.title); await refresh(); }
}

async function deleteSkill(slug) {
  await fetch('/api/learn/skills/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: slug }) });
  toast('Deleted skill');
  await refresh();
}

async function deleteExample(id) {
  await fetch('/api/learn/examples/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: id }) });
  toast('Deleted example');
  await refresh();
}

async function undoCheckpoint(checkpointId) {
  if (!confirm(`Restore Zone 1 files from checkpoint ${checkpointId}?`)) return;
  const r = await fetch('/api/workspace/undo', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ checkpoint_id: checkpointId })
  });
  if (!r.ok) return toast('Undo failed: ' + await r.text(), 'err');
  const d = await r.json();
  toast(`Restored ${(d.restored_files || []).length} file(s) from checkpoint.`);
  await loadWorkspaceInspector();
  await refreshInspectorDiff();
}

async function trainQlora() {
  const box = document.getElementById('qloraJobBox');
  const r = await fetch('/api/learn/train-qlora', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({})
  });
  if (!r.ok) {
    const err = await r.text();
    toast(err, 'err');
    if (box) {
      box.style.display = 'block';
      box.innerHTML = `<span class="meta" style="color:var(--red)">${escapeHtml(err)}</span>`;
    }
    return;
  }
  const d = await r.json();
  toast(`Prepared QLoRA job ${d.job_id} (${d.examples_count} examples) for ${d.target_node}`);
  if (box) {
    box.style.display = 'block';
    box.innerHTML = `<div class="meta" style="margin-bottom:6px;"><b>Job <code>${escapeHtml(d.job_id)}</code></b> · ${d.examples_count} examples · Target: <b>${escapeHtml(d.target_node)}</b></div>
      <div class="copy-row"><code style="font-size:11px;word-break:break-all;">${escapeHtml(d.command)}</code></div>`;
  }
}

async function clearLearnSessions() {
  if (!confirm('Clear recorded local session history? (Approved skills & golden examples are kept.)')) return;
  await fetch('/api/learn/clear-sessions', { method: 'POST' });
  toast('Cleared local session history.');
  await refresh();
}

function renderMcpServers(data) {
  const box = document.getElementById('mcpServersList');
  if (!box) return;
  const servers = (data && data.servers) || [];
  if (!servers.length) {
    box.innerHTML = 'No external MCP servers configured yet.';
    return;
  }
  box.innerHTML = servers.map(s => {
    const escId = s.id.replace(/'/g, "\\'");
    const cmdStr = [s.command, ...(s.args || [])].join(' ');
    return `<div class="row" style="padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;margin-bottom:6px;">
      <div>
        <b>${escapeHtml(s.name)}</b> <code style="margin-left:4px;">${escapeHtml(s.id)}</code>
        <div class="meta" style="font-family:var(--mono)">${escapeHtml(cmdStr)}</div>
      </div>
      <div style="display:flex;gap:6px;">
        <button class="btn-sm" onclick="probeMcpServer('${escId}')">Test / Tools</button>
        <button class="btn-sm btn-ghost" onclick="removeMcpServer('${escId}')">✕</button>
      </div>
    </div>`;
  }).join('');
}

async function addMcpServer() {
  const name = (document.getElementById('mcpSrvName')?.value || '').trim();
  const command = (document.getElementById('mcpSrvCmd')?.value || '').trim();
  const argsRaw = (document.getElementById('mcpSrvArgs')?.value || '').trim();
  if (!name || !command) return toast('Enter MCP server name and command.', 'err');
  const id = name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const args = argsRaw ? argsRaw.split(/\s+/).filter(Boolean) : [];
  const r = await fetch('/api/mcp/servers', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id, name, command, args, env: {}, enabled: true })
  });
  if (!r.ok) return toast('Failed adding MCP server: ' + await r.text(), 'err');
  document.getElementById('mcpSrvName').value = '';
  document.getElementById('mcpSrvCmd').value = '';
  document.getElementById('mcpSrvArgs').value = '';
  toast('Added MCP server: ' + name);
  await refresh();
}

async function removeMcpServer(id) {
  await fetch('/api/mcp/servers/remove', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key: id })
  });
  toast('Removed MCP server: ' + id);
  await refresh();
}

async function probeMcpServer(id) {
  toast('Probing MCP server ' + id + '...');
  const r = await fetch('/api/mcp/servers/probe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key: id })
  });
  if (!r.ok) return toast('MCP probe failed: ' + await r.text(), 'err');
  const d = await r.json();
  const names = (d.tools || []).map(t => t.name).join(', ');
  toast(`${id} ready (${(d.tools || []).length} tools): ${names.slice(0, 120)}`);
}

async function refreshMeshWorkers() {
  const bar = document.getElementById('meshWorkersBar');
  if (!bar) return;
  bar.textContent = 'Probing reachable IDLE inference workers...';
  try {
    const r = await fetch('/api/mesh/workers');
    if (!r.ok) { bar.textContent = 'Failed to probe workers.'; return; }
    const d = await r.json();
    const workers = d.workers || [];
    if (!workers.length) {
      bar.innerHTML = '<span style="color:var(--amber)">No reachable IDLE LLM workers found.</span>';
      return;
    }
    bar.innerHTML = workers.map((w, i) =>
      `<span class="badge IDLE" style="margin-right:6px;">#${i + 1} ${escapeHtml(w.node)} · ${escapeHtml(w.label)} (${escapeHtml(w.vendor)}, score ${w.speed_score})</span>`
    ).join('');
  } catch (e) {
    bar.textContent = 'Error probing workers: ' + String(e);
  }
}

async function runParallelDispatch() {
  const raw = (document.getElementById('dispatchTasksInput')?.value || '').trim();
  const maxTokens = parseInt(document.getElementById('dispatchMaxTokens')?.value || '500', 10) || 500;
  const out = document.getElementById('dispatchResults');
  const btn = document.getElementById('dispatchRunBtn');
  if (!raw) return toast('Enter at least one prompt (one per line).', 'err');
  const lines = raw.split('\n').map(l => l.trim()).filter(Boolean);
  const tasks = lines.map((prompt, idx) => ({ id: `task-${idx + 1}`, prompt, max_tokens: maxTokens }));

  btn.disabled = true;
  btn.textContent = 'Dispatching...';
  out.innerHTML = `<div class="meta">Running ${tasks.length} task(s) concurrently across idle GPUs...</div>`;
  try {
    await refreshMeshWorkers();
    const r = await fetch('/api/mesh/dispatch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tasks, temperature: 0.1 })
    });
    if (!r.ok) {
      out.innerHTML = `<div class="meta" style="color:var(--red)">${escapeHtml(await r.text())}</div>`;
      return;
    }
    const d = await r.json();
    const workersHtml = (d.workers_used || []).map(w =>
      `<span class="badge IDLE" style="margin-right:6px;">${escapeHtml(w.node)} (${escapeHtml(w.label)}): ${w.tasks_completed} task(s) · ${w.avg_tok_s} tok/s</span>`
    ).join('');
    const tasksHtml = (d.results || []).map(t =>
      `<details style="margin-top:8px;padding:8px;background:#080b10;border:1px solid var(--border);border-radius:8px;">
        <summary class="meta" style="cursor:pointer;">
          <b>${escapeHtml(t.id)}</b> → <b>${escapeHtml(t.node)}</b> (${escapeHtml(t.worker_label)}) · ${t.wall_seconds}s · ${t.completion_tokens} tok · <b>${t.tok_s} tok/s</b>${t.error ? ` · <span style="color:var(--red)">${escapeHtml(t.error)}</span>` : ''}
        </summary>
        <pre class="code-box" style="margin-top:6px;max-height:260px;">${escapeHtml(t.content || t.error || '')}</pre>
      </details>`
    ).join('');
    out.innerHTML = `
      <div class="stat-grid" style="grid-template-columns:repeat(3,1fr);margin-bottom:8px;">
        <div class="stat-box"><div class="meta">Wall Time</div><div class="stat-val">${d.wall_seconds}s</div></div>
        <div class="stat-box"><div class="meta">Total Tokens</div><div class="stat-val">${d.total_completion_tokens}</div></div>
        <div class="stat-box"><div class="meta">Aggregate Throughput</div><div class="stat-val" style="color:var(--emerald)">${d.aggregate_tok_s} tok/s</div></div>
      </div>
      <div style="margin-bottom:6px;">${workersHtml}</div>
      ${tasksHtml}
    `;
    toast(`Dispatched ${tasks.length} tasks at ${d.aggregate_tok_s} tok/s aggregate.`);
  } catch (e) {
    out.innerHTML = `<div class="meta" style="color:var(--red)">${escapeHtml(String(e))}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run Parallel Dispatch';
  }
}

loadGenSettings();
(() => {
  const saved = loadAllSessions();
  if (saved.length) {
    switchChatSession(saved[0].id);
  } else {
    renderSessionPicker();
  }
})();
refresh(true);
setInterval(() => refresh(false), 4000);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refresh(false);
});
