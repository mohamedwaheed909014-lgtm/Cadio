const form = document.querySelector('#chat-form');
const promptInput = document.querySelector('#prompt');
const providerSelect = document.querySelector('#provider');
const modelSelect = document.querySelector('#model');
const temperatureInput = document.querySelector('#temperature');
const topKInput = document.querySelector('#top-k');
const allowFallbackInput = document.querySelector('#allow-fallback');
const temperatureValue = document.querySelector('#temperature-value');
const topKValue = document.querySelector('#top-k-value');
const chatWindow = document.querySelector('#chat-window');
const statusPill = document.querySelector('#status-pill');
const codeOutput = document.querySelector('#code-output');
const referencesPanel = document.querySelector('#references');
const validationPanel = document.querySelector('#validation');
const submitButton = document.querySelector('#submit-button');
const copyButton = document.querySelector('#copy-button');
const downloadButton = document.querySelector('#download-button');
const docCount = document.querySelector('#doc-count');
const quickPrompts = document.querySelector('#quick-prompts');

let conversationHistory = [];
let providerMap = new Map();
let latestCode = '';
let defaultModels = {};

function escapeHtml(text) {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function setStatus(message, tone = 'neutral') {
  statusPill.textContent = message;
  statusPill.dataset.tone = tone;
}

function appendMessage(role, content, meta = '') {
  const msg = document.createElement('article');
  msg.className = `message ${role}`;

  const badge = document.createElement('span');
  badge.className = 'message-badge';
  badge.textContent = role === 'user' ? 'Engineer' : 'Copilot';

  const body = document.createElement('div');
  body.className = 'message-body';

  if (role === 'assistant') {
    const pre = document.createElement('pre');
    pre.innerHTML = escapeHtml(content);
    body.appendChild(pre);
  } else {
    body.textContent = content;
  }

  msg.appendChild(badge);
  msg.appendChild(body);

  if (meta) {
    const foot = document.createElement('div');
    foot.className = 'message-meta';
    foot.textContent = meta;
    msg.appendChild(foot);
  }

  chatWindow.appendChild(msg);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return msg;
}

function renderReferences(items) {
  if (!items.length) {
    referencesPanel.className = 'stack-list empty-state';
    referencesPanel.textContent = 'No retrieval results returned.';
    return;
  }

  referencesPanel.className = 'stack-list';
  referencesPanel.innerHTML = items.map((item) => `
    <article class="stack-card">
      <div class="stack-card-top">
        <strong>${escapeHtml(item.title)}</strong>
        <span>score ${item.score}</span>
      </div>
      <p>${escapeHtml(item.excerpt)}</p>
    </article>
  `).join('');
}

function renderValidation(items) {
  if (!items.length) {
    validationPanel.className = 'stack-list empty-state';
    validationPanel.textContent = 'Validation checks will appear after generation.';
    return;
  }

  validationPanel.className = 'stack-list';
  validationPanel.innerHTML = items.map((item) => `
    <article class="stack-card ${item.passed ? 'passed' : 'warning'}">
      <div class="stack-card-top">
        <strong>${escapeHtml(item.label)}</strong>
        <span>${item.passed ? 'pass' : 'review'}</span>
      </div>
      <p>${escapeHtml(item.detail)}</p>
    </article>
  `).join('');
}

function updateModelOptions(providerId, selectedModel = '') {
  const provider = providerMap.get(providerId);
  const models = provider?.models || [];
  modelSelect.innerHTML = models.map((model) => `<option value="${model}">${model}</option>`).join('');
  const preferred = selectedModel || provider?.default_model || models[0] || '';
  if (preferred) {
    modelSelect.value = preferred;
  }
}

async function loadConfig() {
  const [statusResponse, modelsResponse] = await Promise.all([
    fetch('/api/status'),
    fetch('/api/models'),
  ]);

  if (!statusResponse.ok || !modelsResponse.ok) {
    throw new Error('Unable to load service configuration.');
  }

  const status = await statusResponse.json();
  const config = await modelsResponse.json();
  defaultModels = config.defaults;

  docCount.textContent = `${status.documents} docs`;
  providerMap = new Map(config.providers.map((provider) => [provider.id, provider]));

  const availableProviders = config.providers
    .filter((provider) => provider.available)
    .map((provider) => `<option value="${provider.id}">${provider.label}</option>`);

  providerSelect.innerHTML = availableProviders.join('');

  if (!availableProviders.length) {
    throw new Error('No available model providers. Start Ollama or set OPENAI_API_KEY.');
  }

  providerSelect.value = config.defaults.provider;
  if (!providerSelect.value) {
    providerSelect.value = providerSelect.options[0]?.value || '';
  }

  const selectedDefaultModel = providerSelect.value === 'openai'
    ? config.defaults.openai_model
    : config.defaults.ollama_model;
  updateModelOptions(providerSelect.value, selectedDefaultModel);

  setStatus(
    `Ready - ${status.embedding_backend} embeddings - ${status.documents} knowledge files`,
    'success'
  );
}

async function sendPrompt(payload) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || 'Failed to call API.');
  }

  return data;
}

temperatureInput.addEventListener('input', () => {
  temperatureValue.textContent = Number(temperatureInput.value).toFixed(2);
});

topKInput.addEventListener('input', () => {
  topKValue.textContent = topKInput.value;
});

providerSelect.addEventListener('change', () => {
  const selectedDefaultModel = providerSelect.value === 'openai'
    ? defaultModels.openai_model
    : defaultModels.ollama_model;
  updateModelOptions(providerSelect.value, selectedDefaultModel);
});

quickPrompts.addEventListener('click', (event) => {
  const button = event.target.closest('.chip');
  if (!button) return;
  promptInput.value = `Design a ${button.textContent} in valid parametric OpenSCAD with clear parameters and mechanically realistic proportions.`;
  promptInput.focus();
});

copyButton.addEventListener('click', async () => {
  if (!latestCode) return;
  await navigator.clipboard.writeText(latestCode);
  setStatus('OpenSCAD copied to clipboard.', 'success');
});

downloadButton.addEventListener('click', () => {
  if (!latestCode) return;
  const blob = new Blob([latestCode], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'generated_part.scad';
  link.click();
  URL.revokeObjectURL(url);
  setStatus('Downloaded generated_part.scad', 'success');
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) return;

  const payload = {
    prompt,
    provider: providerSelect.value,
    model: modelSelect.value,
    temperature: Number(temperatureInput.value),
    top_k: Number(topKInput.value),
    allow_fallback: allowFallbackInput.checked,
    history: conversationHistory,
  };

  appendMessage('user', prompt);
  const loadingMessage = appendMessage('assistant', 'Generating code for your mechanical part...');

  promptInput.value = '';
  submitButton.disabled = true;
  setStatus(`Generating with ${payload.provider}:${payload.model}`, 'working');

  try {
    const result = await sendPrompt(payload);
    latestCode = result.result || '';

    loadingMessage.remove();
    const meta = result.used_fallback
      ? `${result.provider} - ${result.model} - automatic fallback used`
      : `${result.provider} - ${result.model}`;
    appendMessage('assistant', latestCode || 'No code generated.', meta);

    renderReferences(result.retrieved || []);
    renderValidation(result.validation || []);
    codeOutput.textContent = latestCode || 'No code generated.';

    conversationHistory.push({ role: 'user', content: prompt });
    conversationHistory.push({ role: 'assistant', content: latestCode });

    if (!allowFallbackInput.checked && payload.provider === 'ollama') {
      setStatus(`Ready - Ollama used: ${result.model}`, 'success');
    } else {
      setStatus(
        result.used_fallback
          ? `Ready - fallback used: ${result.provider}:${result.model}`
          : `Ready - generated with ${result.model}`,
        'success'
      );
    }
  } catch (error) {
    loadingMessage.remove();
    appendMessage('assistant', `Error: ${error.message}`, 'generation failed');
    setStatus(error.message, 'error');
  } finally {
    submitButton.disabled = false;
  }
});

loadConfig().catch((error) => {
  setStatus(error.message, 'error');
  codeOutput.textContent = 'The app could not load backend configuration.';
});
