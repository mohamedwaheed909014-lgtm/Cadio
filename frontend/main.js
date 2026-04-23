/* ═══════════════════════════════════════════════════════════════════
   OpenSCAD Mechanical Copilot — main.js
   Chat-native refinement · OpenSCAD-only enforcement · RAG status
═══════════════════════════════════════════════════════════════════ */

// ── DOM ─────────────────────────────────────────────────────────────
const promptInput    = document.querySelector('#prompt');
const providerSelect = document.querySelector('#provider');
const modelSelect    = document.querySelector('#model');
const temperatureInput = document.querySelector('#temperature');
const allowFallback  = document.querySelector('#allow-fallback');
const temperatureVal = document.querySelector('#temperature-value');
const chatWindow     = document.querySelector('#chat-window');
const statusDot      = document.querySelector('#status-dot');
const statusText     = document.querySelector('#status-text');
const codeOutput     = document.querySelector('#code-output');
const codeFilename   = document.querySelector('#code-filename');
const referencesEl   = document.querySelector('#references');
const validationEl   = document.querySelector('#validation');
const submitBtn      = document.querySelector('#submit-button');
const copyBtn        = document.querySelector('#copy-button');
const downloadBtn    = document.querySelector('#download-button');
const docCountEl     = document.querySelector('#doc-count');
const ragModeEl      = document.querySelector('#rag-mode');
const knowledgeFilesEl = document.querySelector('#knowledge-files');
const knowledgeSelectedEl = document.querySelector('#knowledge-selected');
const selectAllKnowledgeBtn = document.querySelector('#select-all-knowledge');
const clearKnowledgeBtn = document.querySelector('#clear-knowledge');
const quickPrompts   = document.querySelector('#quick-prompts');
const clearBtn       = document.querySelector('#clear-button');

// ── State ────────────────────────────────────────────────────────────
let history      = [];   // [{role, content}] full conversation
let lastCode     = '';
let providerMap  = new Map();
let defaultModels = {};
let knowledgeFiles = [];
let selectedKnowledge = new Set();

// ── Helpers ──────────────────────────────────────────────────────────
function escHtml(s) {
  return s.replaceAll('&','&amp;').replaceAll('<','&lt;')
          .replaceAll('>','&gt;').replaceAll('"','&quot;');
}

function setStatus(msg, tone = 'neutral') {
  statusText.textContent    = msg;
  statusText.dataset.tone   = tone;
  statusDot.dataset.tone    = tone;
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 160) + 'px';
}

function stripFences(code) {
  return code.replace(/^```[\w]*\n?/gm, '').replace(/^```\s*$/gm, '').trim();
}

// ── Chat window ──────────────────────────────────────────────────────
function removeWelcome() {
  document.querySelector('.welcome-state')?.remove();
}

function addMessage(role, content = '', meta = '') {
  removeWelcome();
  const art    = document.createElement('article');
  art.className = `message ${role}`;
  const bubble = document.createElement('div');
  bubble.className = 'message-bubble';
  if (role === 'assistant') {
    const pre = document.createElement('pre');
    pre.innerHTML = escHtml(content);
    bubble.appendChild(pre);
  } else {
    bubble.textContent = content;
  }
  art.appendChild(bubble);
  if (meta) {
    const m = document.createElement('div');
    m.className   = 'message-meta';
    m.textContent = meta;
    art.appendChild(m);
  }
  chatWindow.appendChild(art);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return art;
}

function addTyping() {
  removeWelcome();
  const art = document.createElement('article');
  art.className = 'message assistant loading';
  art.innerHTML = `<div class="message-bubble">
    <div class="typing-dots"><span></span><span></span><span></span></div>
    <span>Generating…</span>
  </div>`;
  chatWindow.appendChild(art);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return art;
}

// ── Code panel ───────────────────────────────────────────────────────
function setCode(raw) {
  lastCode = stripFences(raw || '');
  codeOutput.textContent   = lastCode || '// No code generated.';
  codeFilename.textContent = lastCode ? 'generated_part.scad' : 'no file yet';
  copyBtn.disabled         = !lastCode;
  downloadBtn.disabled     = !lastCode;
}

// ── RAG panels ───────────────────────────────────────────────────────
function renderReferences(items) {
  if (!items?.length) {
    referencesEl.className   = 'empty-state';
    referencesEl.textContent = 'No retrieval results returned.';
    return;
  }
  referencesEl.className = 'stack-list';
  referencesEl.innerHTML = items.map(i => `
    <article class="stack-card">
      <div class="stack-card-top">
        <strong>${escHtml(i.title)}</strong>
        <span>score ${i.score}</span>
      </div>
      <div class="stack-card-source">${escHtml(i.source || 'local knowledge')}</div>
      <p>${escHtml(i.excerpt || '')}</p>
    </article>`).join('');
}

function renderValidation(items) {
  if (!items?.length) {
    validationEl.className   = 'empty-state';
    validationEl.textContent = 'Validation checks will appear after generation.';
    return;
  }
  validationEl.className = 'stack-list';
  validationEl.innerHTML = items.map(i => `
    <article class="stack-card ${i.passed ? 'passed' : 'warning'}">
      <div class="stack-card-top">
        <strong>${escHtml(i.label)}</strong>
        <span>${i.passed ? '✓ pass' : '⚠ review'}</span>
      </div>
      <p>${escHtml(i.detail)}</p>
    </article>`).join('');
}

// ── Provider / model selects ─────────────────────────────────────────
function renderKnowledgeFiles() {
  if (!knowledgeFiles.length) {
    knowledgeFilesEl.className = 'knowledge-files empty-knowledge';
    knowledgeFilesEl.textContent = 'No knowledge files found.';
    knowledgeSelectedEl.textContent = '0 selected';
    return;
  }

  knowledgeFilesEl.className = 'knowledge-files';
  knowledgeFilesEl.innerHTML = knowledgeFiles.map(doc => `
    <label class="knowledge-file">
      <input type="checkbox" value="${escHtml(doc.id)}" ${selectedKnowledge.has(doc.id) ? 'checked' : ''} />
      <span>
        <strong>${escHtml(doc.title)}</strong>
        <small>${Math.round((doc.chars || 0) / 100) / 10}k chars</small>
      </span>
    </label>`).join('');
  knowledgeSelectedEl.textContent = `${selectedKnowledge.size} selected`;
}

function updateModels(providerId, preferred = '') {
  const prov   = providerMap.get(providerId);
  const models = prov?.models || [];
  modelSelect.innerHTML = models.map(m => `<option value="${m}">${m}</option>`).join('');
  const pick = preferred || prov?.default_model || models[0] || '';
  if (pick) modelSelect.value = pick;
}

// ── Config load ──────────────────────────────────────────────────────
async function loadConfig() {
  const [sr, mr, kr] = await Promise.all([fetch('/api/status'), fetch('/api/models'), fetch('/api/knowledge')]);
  if (!sr.ok || !mr.ok || !kr.ok) throw new Error('Could not load backend configuration.');

  const status = await sr.json();
  const config = await mr.json();
  const knowledge = await kr.json();
  defaultModels = config.defaults;

  // Update pills
  docCountEl.textContent = `${status.knowledge_files || status.documents} knowledge files`;
  ragModeEl.textContent = status.rag_mode || 'file-level RAG';
  knowledgeFiles = knowledge.documents || [];
  selectedKnowledge = new Set();
  renderKnowledgeFiles();

  providerMap = new Map(config.providers.map(p => [p.id, p]));
  const available = config.providers.filter(p => p.available);
  if (!available.length) throw new Error('No providers available. Start Ollama or set OPENAI_API_KEY.');

  providerSelect.innerHTML = available.map(p =>
    `<option value="${p.id}">${p.label}</option>`
  ).join('');
  providerSelect.value = config.defaults.provider || available[0].id;

  const defModel = providerSelect.value === 'openai'
    ? config.defaults.openai_model
    : config.defaults.ollama_model;
  updateModels(providerSelect.value, defModel);

  submitBtn.disabled = false;

  const embed = status.embedding_model || status.embedding_backend;
  setStatus(
    `Ready - file RAG - ${status.knowledge_files || status.documents} files - ${embed}`,
    'success'
  );
}

// ── Core send ────────────────────────────────────────────────────────
async function send(userText) {
  const payload = {
    prompt:        userText,
    provider:      providerSelect.value,
    model:         modelSelect.value,
    temperature:   Number(temperatureInput.value),
    allow_fallback: allowFallback.checked,
    selected_doc_ids: Array.from(selectedKnowledge),
    history,
  };

  addMessage('user', userText);
  const typing = addTyping();
  submitBtn.disabled = true;
  setStatus(`Generating · ${payload.provider}:${payload.model}`, 'working');

  try {
    const res = await fetch('/api/chat', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'API error.');

    const code = stripFences(data.result || '');
    typing.remove();

    const meta = data.used_fallback
      ? `${data.provider} · ${data.model} · fallback used`
      : `${data.provider} · ${data.model}`;
    addMessage('assistant', code || '// No code returned.', meta);

    setCode(code);
    renderReferences(data.retrieved  || []);
    renderValidation(data.validation || []);

    history.push({ role: 'user',      content: userText });
    history.push({ role: 'assistant', content: code });

    setStatus(
      data.used_fallback
        ? `Ready · fallback: ${data.provider}:${data.model}`
        : `Ready · ${data.model}`,
      'success'
    );
  } catch (err) {
    typing.remove();
    addMessage('assistant', `// Error: ${err.message}`);
    setStatus(err.message, 'error');
  } finally {
    submitBtn.disabled = false;
  }
}

// ── Events ────────────────────────────────────────────────────────────
temperatureInput.addEventListener('input', () => {
  temperatureVal.textContent = Number(temperatureInput.value).toFixed(2);
});

providerSelect.addEventListener('change', () => {
  const pref = providerSelect.value === 'openai'
    ? defaultModels.openai_model
    : defaultModels.ollama_model;
  updateModels(providerSelect.value, pref);
});

knowledgeFilesEl.addEventListener('change', e => {
  const box = e.target.closest('input[type="checkbox"]');
  if (!box) return;
  if (box.checked) {
    selectedKnowledge.add(box.value);
  } else {
    selectedKnowledge.delete(box.value);
  }
  knowledgeSelectedEl.textContent = `${selectedKnowledge.size} selected`;
});

selectAllKnowledgeBtn.addEventListener('click', () => {
  selectedKnowledge = new Set(knowledgeFiles.map(doc => doc.id));
  renderKnowledgeFiles();
});

clearKnowledgeBtn.addEventListener('click', () => {
  selectedKnowledge = new Set();
  renderKnowledgeFiles();
});

quickPrompts.addEventListener('click', e => {
  const chip = e.target.closest('.chip');
  if (!chip) return;
  promptInput.value = `Design a ${chip.textContent.trim()} in parametric OpenSCAD with clearly named parameters and mechanically realistic proportions.`;
  autoResize(promptInput);
  promptInput.focus();
});

promptInput.addEventListener('input', () => autoResize(promptInput));

promptInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    handleSubmit();
  }
});

submitBtn.addEventListener('click', handleSubmit);

function handleSubmit() {
  const text = promptInput.value.trim();
  if (!text || submitBtn.disabled) return;
  promptInput.value = '';
  autoResize(promptInput);
  send(text);
}

// Copy button
copyBtn.addEventListener('click', async () => {
  if (!lastCode) return;
  await navigator.clipboard.writeText(lastCode);
  const orig = copyBtn.textContent;
  copyBtn.textContent = '✓ Copied';
  setTimeout(() => { copyBtn.textContent = orig; }, 2000);
  setStatus('Copied to clipboard.', 'success');
});

// Download button
downloadBtn.addEventListener('click', () => {
  if (!lastCode) return;
  const blob = new Blob([lastCode], { type: 'text/plain;charset=utf-8' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = 'generated_part.scad'; a.click();
  URL.revokeObjectURL(url);
  setStatus('Downloaded generated_part.scad', 'success');
});

// Clear conversation
clearBtn.addEventListener('click', () => {
  history  = [];
  lastCode = '';
  chatWindow.innerHTML = `
    <div class="welcome-state">
      <div class="welcome-icon">⬡</div>
      <div class="welcome-title">What would you like to design?</div>
      <div class="welcome-body">
        Describe any mechanical part to get parametric OpenSCAD instantly.
        After generation just keep chatting to refine — change dimensions,
        add features, or ask follow-up questions exactly as you would
        in a normal conversation.
      </div>
      <div class="welcome-examples">
        <span class="example-tag">Try: "change bore to 25 mm"</span>
        <span class="example-tag">Try: "add chamfers to top edges"</span>
        <span class="example-tag">Try: "increase wall thickness to 10 mm"</span>
        <span class="example-tag">Try: "make the mounting holes M5"</span>
      </div>
    </div>`;
  codeOutput.textContent   = '// Parametric OpenSCAD code will appear here.\n// Describe a part to get started, then keep chatting to refine it.';
  codeFilename.textContent = 'no file yet';
  copyBtn.disabled = downloadBtn.disabled = true;
  referencesEl.className = validationEl.className = 'empty-state';
  referencesEl.textContent = 'No retrieval results yet.';
  validationEl.textContent = 'Checks appear after generation.';
  setStatus('New conversation started.', 'success');
});

// ── Boot ─────────────────────────────────────────────────────────────
submitBtn.disabled = true;
loadConfig().catch(err => {
  setStatus(err.message, 'error');
  codeOutput.textContent = `// Could not load backend configuration.\n// ${err.message}`;
});
