const state = {
  file: null,
  jobId: null,
  pollTimer: null,
  page: 1,
  pageSize: 20,
  totalPages: 1,
  query: '',
  category: '',
  sender: '',
  dateFrom: '',
  dateTo: '',
  minConfidence: 0,
  labels: [],
  stats: null
};
let authMode = 'login';
let authenticated = false;
const REMEMBERED_USERS_KEY = 'toxiscope.saved-usernames';

const elements = Object.fromEntries([
  'file-input', 'drop-zone', 'selected-file', 'analyze-button', 'job-status',
  'model-name', 'results-section', 'result-caption', 'stat-total', 'stat-toxic',
  'stat-toxic-share', 'stat-confidence', 'stat-time', 'result-model',
  'category-chart', 'messages-count', 'messages-body', 'empty-results',
  'search-input', 'category-filter', 'page-label', 'previous-page',
  'confidence-filter', 'confidence-value', 'next-page', 'export-csv',
  'export-json', 'toast', 'sender-filter', 'date-from-filter',
  'date-to-filter', 'reset-filters', 'model-section-name',
  'destructive-chart', 'destructive-percentage', 'destructive-count',
  'auth-screen', 'auth-form', 'auth-username', 'auth-password',
  'auth-title', 'auth-description', 'auth-submit', 'auth-message',
  'login-mode', 'register-mode', 'password-hint', 'app-shell',
  'account-name', 'logout-button', 'password-visibility-toggle',
  'remembered-accounts', 'manage-users-button', 'admin-users-section',
  'admin-users-list', 'close-users-button'
].map(id => [id, document.getElementById(id)]));
const navigationLinks = [...document.querySelectorAll('.nav-item[data-section]')];

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add('visible');
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(
    () => elements.toast.classList.remove('visible'),
    4200
  );
}

function getRememberedUsernames() {
  try {
    const saved = window.localStorage.getItem(REMEMBERED_USERS_KEY);
    if (!saved) return [];
    const usernames = JSON.parse(saved);
    if (!Array.isArray(usernames)) throw new TypeError('Expected a username list');
    return [...new Set(usernames.filter(
      username => typeof username === 'string'
        && /^[A-Za-z0-9_-]{3,32}$/.test(username)
    ))].slice(0, 5);
  } catch (error) {
    try {
      window.localStorage.removeItem(REMEMBERED_USERS_KEY);
    } catch (storageError) {
      showToast('Браузер запретил доступ к сохранённым аккаунтам.');
    }
    showToast('Сохранённые подсказки аккаунтов сброшены из-за повреждённых данных.');
    return [];
  }
}

function refreshRememberedUsernames() {
  const usernames = getRememberedUsernames();
  elements['remembered-accounts'].replaceChildren();
  for (const username of usernames) {
    const option = document.createElement('option');
    option.value = username;
    elements['remembered-accounts'].append(option);
  }
  if (!elements['auth-username'].value && usernames.length) {
    elements['auth-username'].value = usernames[0];
  }
}

function rememberUsername(username) {
  try {
    const usernames = getRememberedUsernames()
      .filter(saved => saved.toLowerCase() !== username.toLowerCase());
    usernames.unshift(username);
    window.localStorage.setItem(
      REMEMBERED_USERS_KEY,
      JSON.stringify(usernames.slice(0, 5))
    );
    refreshRememberedUsernames();
  } catch (error) {
    showToast('Не удалось сохранить подсказку имени аккаунта в браузере.');
  }
}

function setStatus(message, busy = false) {
  elements['job-status'].replaceChildren();
  elements['job-status'].classList.toggle('visible', Boolean(message));
  if (!message) return;
  if (busy) {
    const spinner = document.createElement('span');
    spinner.className = 'spinner';
    elements['job-status'].append(spinner);
  }
  const text = document.createElement('span');
  text.textContent = message;
  elements['job-status'].append(text);
}

function selectFile(file) {
  if (!file) return;
  const extension = file.name.split('.').pop().toLowerCase();
  if (!['html', 'json'].includes(extension)) {
    showToast('Выберите Telegram-экспорт в формате HTML или JSON.');
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    showToast('Размер файла превышает ограничение 50 МБ.');
    return;
  }
  state.file = file;
  elements['selected-file'].textContent =
    `${file.name} · ${(file.size / (1024 * 1024)).toFixed(2)} МБ`;
  elements['drop-zone'].classList.add('has-file');
  elements['analyze-button'].disabled = false;
  setStatus('');
}

elements['file-input'].addEventListener('change', event => {
  selectFile(event.target.files[0]);
});

for (const eventName of ['dragenter', 'dragover']) {
  elements['drop-zone'].addEventListener(eventName, event => {
    event.preventDefault();
    elements['drop-zone'].classList.add('drag-over');
  });
}
for (const eventName of ['dragleave', 'drop']) {
  elements['drop-zone'].addEventListener(eventName, event => {
    event.preventDefault();
    elements['drop-zone'].classList.remove('drag-over');
  });
}
elements['drop-zone'].addEventListener('drop', event => {
  selectFile(event.dataTransfer.files[0]);
});

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.detail || `Ошибка сервера (${response.status})`);
    error.status = response.status;
    if (response.status === 401 && authenticated) {
      authenticated = false;
      clearAccountData();
      showAuthScreen('Сессия завершилась. Войдите снова.');
    }
    throw error;
  }
  return data;
}

async function startAnalysis() {
  if (!state.file) return;
  state.query = '';
  state.category = '';
  state.sender = '';
  state.dateFrom = '';
  state.dateTo = '';
  state.minConfidence = 0;
  state.page = 1;
  elements['search-input'].value = '';
  elements['sender-filter'].value = '';
  elements['date-from-filter'].value = '';
  elements['date-to-filter'].value = '';
  elements['confidence-filter'].value = '0';
  elements['confidence-value'].textContent = '0%';
  if (state.pollTimer) window.clearTimeout(state.pollTimer);
  elements['analyze-button'].disabled = true;
  setStatus('Загружаем файл и запускаем анализ…', true);
  try {
    const formData = new FormData();
    formData.append('file', state.file);
    const job = await requestJson('/api/analyses', {
      method: 'POST',
      body: formData
    });
    state.jobId = job.id;
    state.page = 1;
    pollJob();
  } catch (error) {
    setStatus('');
    elements['analyze-button'].disabled = false;
    showToast(error.message);
  }
}
elements['analyze-button'].addEventListener('click', startAnalysis);

async function pollJob() {
  if (!state.jobId) return;
  try {
    const job = await requestJson(`/api/analyses/${state.jobId}`);
    if (job.status === 'queued' || job.status === 'running') {
      setStatus(
        job.status === 'queued'
          ? 'Анализ ожидает свободную очередь…'
          : 'RuModernBERT анализирует сообщения…',
        true
      );
      state.pollTimer = window.setTimeout(pollJob, 1100);
      return;
    }
    if (job.status === 'failed') {
      throw new Error(job.error || 'Не удалось проанализировать переписку.');
    }
    setStatus('Анализ завершён.');
    elements['analyze-button'].disabled = false;
    state.labels = job.labels;
    state.stats = job.stats;
    elements['results-section'].classList.remove('hidden');
    setNavigationAvailability('results-section', true);
    renderSummary(job);
    await loadMessages();
    elements['results-section'].scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (error) {
    window.clearTimeout(state.pollTimer);
    setStatus('');
    elements['analyze-button'].disabled = false;
    showToast(error.message);
  }
}

function setNavigationAvailability(sectionId, available) {
  const link = navigationLinks.find(item => item.dataset.section === sectionId);
  if (!link) return;
  link.classList.toggle('is-disabled', !available);
  link.setAttribute('aria-disabled', String(!available));
  link.tabIndex = available ? 0 : -1;
}

function setActiveNavigation(sectionId) {
  for (const link of navigationLinks) {
    const active = link.dataset.section === sectionId;
    link.classList.toggle('active', active);
    if (active) {
      link.setAttribute('aria-current', 'location');
    } else {
      link.removeAttribute('aria-current');
    }
  }
}

for (const link of navigationLinks) {
  link.addEventListener('click', event => {
    if (link.getAttribute('aria-disabled') === 'true') {
      event.preventDefault();
      return;
    }
    const section = document.getElementById(link.dataset.section);
    if (!section) return;
    event.preventDefault();
    setActiveNavigation(link.dataset.section);
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
}

const navigationSections = navigationLinks
  .map(link => document.getElementById(link.dataset.section))
  .filter(Boolean);
let navigationUpdateScheduled = false;
window.addEventListener('scroll', () => {
  if (navigationUpdateScheduled) return;
  navigationUpdateScheduled = true;
  window.requestAnimationFrame(() => {
    navigationUpdateScheduled = false;
    const currentSection = navigationSections
      .filter(section => !section.classList.contains('hidden'))
      .filter(section => section.getBoundingClientRect().top <= 150)
      .sort((left, right) =>
        left.getBoundingClientRect().top - right.getBoundingClientRect().top
      )
      .at(-1);
    setActiveNavigation(currentSection?.id || 'overview');
  });
}, { passive: true });

function formatNumber(value) {
  return new Intl.NumberFormat('ru-RU').format(Number(value || 0));
}

function renderSummary(job) {
  const stats = job.stats || {};
  const distribution = stats.class_distribution || {};
  const toxic = Number(stats.toxic_messages || 0);
  const total = Number(stats.processed_messages || 0);
  const destructiveShare = total
    ? Math.max(0, Math.min(100, Number(stats.destructive_percentage || 0)))
    : 0;
  const meanConfidence = Number(stats.avg_confidence || 0);
  elements['result-caption'].textContent =
    `${job.filename} · ${formatNumber(stats.total_messages)} сообщений всего`;
  elements['stat-total'].textContent = formatNumber(total);
  elements['stat-toxic'].textContent = formatNumber(toxic);
  elements['stat-toxic-share'].textContent =
    `${total ? ((toxic / total) * 100).toFixed(1).replace('.', ',') : '0'}% от обработанных сообщений`;
  elements['stat-confidence'].textContent =
    `${(meanConfidence * 100).toFixed(1).replace('.', ',')}%`;
  elements['destructive-percentage'].textContent =
    `${destructiveShare.toFixed(1).replace('.', ',')}%`;
  elements['destructive-chart'].style.setProperty(
    '--destructive-share', `${destructiveShare}%`
  );
  elements['destructive-chart'].setAttribute(
    'aria-label',
    `Деструктивными классифицировано ${formatNumber(toxic)} из ${formatNumber(total)} сообщений, ${destructiveShare.toFixed(1).replace('.', ',')} процента`
  );
  elements['destructive-count'].textContent =
    `${formatNumber(toxic)} из ${formatNumber(total)} сообщений`;
  elements['stat-time'].textContent =
    `${Number(stats.processing_time_seconds || 0).toFixed(1).replace('.', ',')} с`;
  elements['result-model'].textContent = job.model || 'RuModernBERT';
  renderCategories(distribution);

  elements['category-filter'].replaceChildren();
  const allOption = document.createElement('option');
  allOption.value = '';
  allOption.textContent = 'Все категории';
  elements['category-filter'].append(allOption);
  for (const label of state.labels) {
    const option = document.createElement('option');
    option.value = label;
    option.textContent = label;
    elements['category-filter'].append(option);
  }
  elements['category-filter'].value = state.category;
}

const categoryColors = ['#8173ed', '#ef9d72', '#58b68a', '#65a5d9', '#c07bd5', '#e3b554', '#6bb5b0'];
function renderCategories(distribution) {
  const entries = Object.entries(distribution)
    .sort((left, right) => right[1] - left[1]);
  const maxCount = Math.max(1, ...entries.map(([, count]) => Number(count)));
  elements['category-chart'].replaceChildren();
  for (const [index, [label, count]] of entries.entries()) {
    const row = document.createElement('div');
    row.className = 'category-row';
    const name = document.createElement('span');
    name.textContent = label;
    const track = document.createElement('div');
    track.className = 'category-track';
    const bar = document.createElement('div');
    bar.className = 'category-bar';
    bar.style.width = `${Math.max(1, Number(count) / maxCount * 100)}%`;
    bar.style.background = categoryColors[index % categoryColors.length];
    track.append(bar);
    const value = document.createElement('span');
    value.className = 'category-count';
    value.textContent = formatNumber(count);
    row.append(name, track, value);
    elements['category-chart'].append(row);
  }
}

function createCell(text, className = '') {
  const cell = document.createElement('td');
  if (className) cell.className = className;
  cell.textContent = text;
  return cell;
}

function renderMessages(messages, result) {
  const selectedSender = state.sender;
  elements['sender-filter'].replaceChildren();
  const allSendersOption = document.createElement('option');
  allSendersOption.value = '';
  allSendersOption.textContent = 'Все участники';
  elements['sender-filter'].append(allSendersOption);
  for (const sender of result.available_senders || []) {
    const option = document.createElement('option');
    option.value = sender;
    option.textContent = sender;
    elements['sender-filter'].append(option);
  }
  elements['sender-filter'].value = selectedSender;
  elements['messages-body'].replaceChildren();
  elements['empty-results'].classList.toggle('hidden', messages.length > 0);
  elements['messages-count'].textContent =
    `${formatNumber(result.total_filtered)} сообщений · порог ${Math.round(result.min_confidence * 100)}%`;
  elements['page-label'].textContent =
    `Страница ${result.page} из ${result.total_pages}`;
  elements['previous-page'].disabled = result.page <= 1;
  elements['next-page'].disabled = result.page >= result.total_pages;
  state.totalPages = result.total_pages;

  for (const message of messages) {
    const row = document.createElement('tr');
    const text = document.createElement('td');
    text.className = 'message-cell';
    const messageText = document.createElement('div');
    messageText.className = 'message-preview';
    messageText.textContent = message.text || '—';
    messageText.title = message.text || '';
    const detailsButton = document.createElement('button');
    detailsButton.className = 'message-details-toggle';
    detailsButton.type = 'button';
    detailsButton.setAttribute('aria-expanded', 'false');
    detailsButton.textContent = 'Подробнее';
    text.append(messageText, detailsButton);
    const author = createCell(message.sender || 'Неизвестный', 'author-cell');
    const categoryCell = document.createElement('td');
    const pill = document.createElement('span');
    pill.className = `category-pill${message.prediction === 'Не токсичность' ? ' neutral' : ''}`;
    pill.textContent = message.prediction;
    categoryCell.append(pill);
    const confidenceCell = document.createElement('td');
    confidenceCell.className = 'confidence-cell';
    const confidence = Math.max(0, Math.min(1, Number(message.confidence || 0)));
    const value = document.createElement('div');
    value.className = 'confidence-value';
    const percent = document.createElement('span');
    percent.textContent = `${(confidence * 100).toFixed(0)}%`;
    const sentiment = document.createElement('span');
    sentiment.textContent = message.sentiment || '';
    value.append(percent, sentiment);
    const track = document.createElement('div');
    track.className = 'confidence-track';
    const bar = document.createElement('span');
    bar.style.width = `${confidence * 100}%`;
    track.append(bar);
    confidenceCell.append(value, track);
    row.append(text, author, categoryCell, confidenceCell);
    elements['messages-body'].append(row);

    const detailsRow = document.createElement('tr');
    detailsRow.className = 'message-details-row';
    detailsRow.hidden = true;
    const detailsCell = document.createElement('td');
    detailsCell.colSpan = 4;
    const details = document.createElement('div');
    details.className = 'message-details';
    const detailsHeader = document.createElement('div');
    detailsHeader.className = 'details-meta';
    for (const [label, valueText] of [
      ['Дата', message.timestamp || 'Не указана'],
      ['Тональность', message.sentiment || 'Не определена'],
      ['Предсказанный класс', message.prediction]
    ]) {
      const meta = document.createElement('div');
      meta.className = 'details-meta-item';
      const metaLabel = document.createElement('span');
      metaLabel.textContent = label;
      const metaValue = document.createElement('strong');
      metaValue.textContent = valueText;
      meta.append(metaLabel, metaValue);
      detailsHeader.append(meta);
    }
    const probabilitiesHeading = document.createElement('div');
    probabilitiesHeading.className = 'details-probabilities-heading';
    probabilitiesHeading.textContent = 'Вероятности по категориям';
    const probabilityList = document.createElement('div');
    probabilityList.className = 'probability-list';
    const probabilities = Object.entries(message.probabilities || {})
      .sort((left, right) => right[1] - left[1]);
    for (const [label, probability] of probabilities) {
      const probabilityItem = document.createElement('div');
      probabilityItem.className = 'probability-item';
      const probabilityLabel = document.createElement('span');
      probabilityLabel.textContent = label;
      const probabilityValue = document.createElement('strong');
      probabilityValue.textContent =
        `${(Number(probability) * 100).toFixed(1).replace('.', ',')}%`;
      probabilityItem.append(probabilityLabel, probabilityValue);
      probabilityList.append(probabilityItem);
    }
    details.append(detailsHeader);
    const contextMessages = message.context || {};
    for (const [direction, label] of [
      ['previous', 'Предыдущее сообщение'],
      ['next', 'Следующее сообщение']
    ]) {
      const contextMessage = contextMessages[direction];
      if (!contextMessage) continue;
      const contextBlock = document.createElement('div');
      contextBlock.className = 'message-context';
      const contextHeading = document.createElement('span');
      contextHeading.textContent = label;
      const contextBody = document.createElement('p');
      const contextDate = contextMessage.timestamp
        ? ` · ${contextMessage.timestamp}`
        : '';
      contextBody.textContent =
        `${contextMessage.sender || 'Неизвестный'}${contextDate}: ${contextMessage.text || '—'}`;
      contextBlock.append(contextHeading, contextBody);
      details.append(contextBlock);
    }
    details.append(probabilitiesHeading, probabilityList);
    detailsCell.append(details);
    detailsRow.append(detailsCell);
    elements['messages-body'].append(detailsRow);
  }
}

elements['messages-body'].addEventListener('click', event => {
  const button = event.target.closest('.message-details-toggle');
  if (!button) return;
  const messageRow = button.closest('tr');
  const detailsRow = messageRow.nextElementSibling;
  const expanded = button.getAttribute('aria-expanded') === 'true';
  button.setAttribute('aria-expanded', String(!expanded));
  button.textContent = expanded ? 'Подробнее' : 'Скрыть';
  detailsRow.hidden = expanded;
});

async function loadMessages() {
  if (!state.jobId) return;
  const params = new URLSearchParams({
    page: state.page,
    page_size: state.pageSize,
    query: state.query,
    category: state.category,
    sender: state.sender,
    min_confidence: state.minConfidence
  });
  if (state.dateFrom) params.set('date_from', state.dateFrom);
  if (state.dateTo) params.set('date_to', state.dateTo);
  const result = await requestJson(`/api/analyses/${state.jobId}?${params}`);
  renderMessages(result.messages, result);
}

function handleFilterChange() {
  state.page = 1;
  loadMessages().catch(error => showToast(error.message));
}

elements['search-input'].addEventListener('input', () => {
  state.query = elements['search-input'].value;
  state.page = 1;
  window.clearTimeout(loadMessages.timer);
  loadMessages.timer = window.setTimeout(() => {
    loadMessages().catch(error => showToast(error.message));
  }, 250);
});
elements['category-filter'].addEventListener('change', () => {
  state.category = elements['category-filter'].value;
  handleFilterChange();
});
elements['sender-filter'].addEventListener('change', () => {
  state.sender = elements['sender-filter'].value;
  handleFilterChange();
});
elements['date-from-filter'].addEventListener('change', () => {
  state.dateFrom = elements['date-from-filter'].value;
  handleFilterChange();
});
elements['date-to-filter'].addEventListener('change', () => {
  state.dateTo = elements['date-to-filter'].value;
  handleFilterChange();
});
elements['reset-filters'].addEventListener('click', () => {
  state.query = '';
  state.category = '';
  state.sender = '';
  state.dateFrom = '';
  state.dateTo = '';
  state.minConfidence = 0;
  elements['search-input'].value = '';
  elements['category-filter'].value = '';
  elements['sender-filter'].value = '';
  elements['date-from-filter'].value = '';
  elements['date-to-filter'].value = '';
  elements['confidence-filter'].value = '0';
  elements['confidence-value'].textContent = '0%';
  handleFilterChange();
});
elements['confidence-filter'].addEventListener('input', () => {
  state.minConfidence = Number(elements['confidence-filter'].value) / 100;
  elements['confidence-value'].textContent =
    `${elements['confidence-filter'].value}%`;
  state.page = 1;
  window.clearTimeout(loadMessages.timer);
  loadMessages.timer = window.setTimeout(() => {
    loadMessages().catch(error => showToast(error.message));
  }, 180);
});
elements['previous-page'].addEventListener('click', () => {
  if (state.page > 1) {
    state.page -= 1;
    loadMessages().catch(error => showToast(error.message));
  }
});
elements['next-page'].addEventListener('click', () => {
  if (state.page < state.totalPages) {
    state.page += 1;
    loadMessages().catch(error => showToast(error.message));
  }
});

for (const [button, format] of [
  [elements['export-csv'], 'csv'],
  [elements['export-json'], 'json']
]) {
  button.addEventListener('click', () => {
    if (!state.jobId) return;
    window.location.href = `/api/analyses/${state.jobId}/export?format=${format}`;
  });
}

function showAuthScreen(message = '') {
  elements['app-shell'].classList.add('hidden');
  elements['auth-screen'].classList.remove('hidden');
  elements['auth-message'].textContent = message;
  elements['auth-username'].focus();
}

function setAuthMode(mode) {
  authMode = mode;
  const isRegister = mode === 'register';
  elements['login-mode'].classList.toggle('active', !isRegister);
  elements['register-mode'].classList.toggle('active', isRegister);
  elements['login-mode'].setAttribute('aria-pressed', String(!isRegister));
  elements['register-mode'].setAttribute('aria-pressed', String(isRegister));
  elements['auth-title'].textContent = isRegister
    ? 'Создайте аккаунт'
    : 'Войдите в ToxiScope';
  elements['auth-description'].textContent = isRegister
    ? 'Придумайте имя пользователя и пароль для личного пространства.'
    : 'Ваши анализы доступны только после входа в аккаунт.';
  elements['auth-submit'].textContent = isRegister ? 'Создать аккаунт' : 'Войти';
  elements['auth-password'].autocomplete = isRegister
    ? 'new-password'
    : 'current-password';
  elements['password-hint'].classList.toggle('hidden', !isRegister);
  elements['auth-message'].textContent = '';
}

function clearAccountData() {
  if (state.pollTimer) window.clearTimeout(state.pollTimer);
  state.file = null;
  state.jobId = null;
  state.page = 1;
  state.query = '';
  state.category = '';
  state.sender = '';
  state.dateFrom = '';
  state.dateTo = '';
  state.minConfidence = 0;
  state.labels = [];
  state.stats = null;
  elements['file-input'].value = '';
  elements['selected-file'].textContent = '';
  elements['drop-zone'].classList.remove('has-file');
  elements['analyze-button'].disabled = true;
  elements['results-section'].classList.add('hidden');
  elements['messages-body'].replaceChildren();
  elements['result-caption'].textContent = '';
  elements['category-chart'].replaceChildren();
  elements['destructive-percentage'].textContent = '—%';
  elements['destructive-count'].textContent = 'Дождитесь результатов анализа';
  elements['destructive-chart'].style.setProperty('--destructive-share', '0%');
  elements['admin-users-section'].classList.add('hidden');
  elements['admin-users-list'].replaceChildren();
  elements['manage-users-button'].classList.add('hidden');
  elements['search-input'].value = '';
  elements['category-filter'].replaceChildren();
  elements['sender-filter'].replaceChildren();
  elements['stat-total'].textContent = '—';
  elements['stat-toxic'].textContent = '—';
  elements['stat-toxic-share'].textContent = '—';
  elements['stat-confidence'].textContent = '—';
  elements['stat-time'].textContent = '—';
  setStatus('');
  setNavigationAvailability('results-section', false);
}

async function enterApplication(user) {
  authenticated = true;
  elements['account-name'].textContent = user.username;
  elements['manage-users-button'].classList.toggle(
    'hidden', user.role !== 'admin'
  );
  elements['auth-screen'].classList.add('hidden');
  elements['app-shell'].classList.remove('hidden');
  try {
    const health = await requestJson('/api/health');
    elements['model-name'].textContent = health.model;
    elements['model-section-name'].textContent = health.model;
  } catch (error) {
    elements['model-name'].textContent = 'API недоступен';
    elements['model-section-name'].textContent = 'API недоступен';
    showToast(error.message);
  }
}

elements['password-visibility-toggle'].addEventListener('click', () => {
  const isVisible = elements['auth-password'].type === 'text';
  elements['auth-password'].type = isVisible ? 'password' : 'text';
  elements['password-visibility-toggle'].setAttribute(
    'aria-pressed', String(!isVisible)
  );
  elements['password-visibility-toggle'].setAttribute(
    'aria-label', isVisible ? 'Показать пароль' : 'Скрыть пароль'
  );
});
elements['login-mode'].addEventListener('click', () => setAuthMode('login'));
elements['register-mode'].addEventListener('click', () => setAuthMode('register'));
elements['auth-form'].addEventListener('submit', async event => {
  event.preventDefault();
  elements['auth-submit'].disabled = true;
  elements['auth-message'].textContent = '';
  const credentials = {
    username: elements['auth-username'].value,
    password: elements['auth-password'].value
  };
  try {
    const endpoint = authMode === 'register' ? 'register' : 'login';
    const result = await requestJson(`/api/auth/${endpoint}`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(credentials)
    });
    rememberUsername(result.user.username);
    elements['auth-password'].value = '';
    await enterApplication(result.user);
  } catch (error) {
    elements['auth-message'].textContent = error.message;
  } finally {
    elements['auth-submit'].disabled = false;
  }
});

async function loadAdminUsers() {
  const result = await requestJson('/api/auth/users');
  elements['admin-users-list'].replaceChildren();
  for (const user of result.users) {
    const row = document.createElement('div');
    row.className = 'admin-user-row';
    const meta = document.createElement('div');
    meta.className = 'admin-user-meta';
    const username = document.createElement('strong');
    username.textContent = user.username;
    const role = document.createElement('span');
    role.textContent = user.role === 'admin'
      ? 'Администратор'
      : 'Пользователь';
    meta.append(username, role);
    row.append(meta);
    if (user.role !== 'admin') {
      const deleteButton = document.createElement('button');
      deleteButton.className = 'admin-user-delete';
      deleteButton.type = 'button';
      deleteButton.dataset.userId = user.id;
      deleteButton.textContent = 'Удалить аккаунт и данные';
      row.append(deleteButton);
    }
    elements['admin-users-list'].append(row);
  }
  if (!result.users.length) {
    const empty = document.createElement('p');
    empty.className = 'admin-user-row-empty';
    empty.textContent = 'Аккаунтов пока нет.';
    elements['admin-users-list'].append(empty);
  }
}

elements['manage-users-button'].addEventListener('click', async () => {
  const opening = elements['admin-users-section'].classList.contains('hidden');
  elements['admin-users-section'].classList.toggle('hidden', !opening);
  if (!opening) return;
  try {
    await loadAdminUsers();
    elements['admin-users-section'].scrollIntoView({
      behavior: 'smooth',
      block: 'start'
    });
  } catch (error) {
    showToast(error.message);
  }
});
elements['close-users-button'].addEventListener('click', () => {
  elements['admin-users-section'].classList.add('hidden');
});
elements['admin-users-list'].addEventListener('click', async event => {
  const button = event.target.closest('.admin-user-delete[data-user-id]');
  if (!button) return;
  const userRow = button.closest('.admin-user-row');
  const username = userRow.querySelector('.admin-user-meta strong').textContent;
  if (!window.confirm(
    `Удалить аккаунт «${username}» и его данные анализов? Это действие необратимо.`
  )) return;
  button.disabled = true;
  try {
    const result = await requestJson(
      `/api/auth/users/${encodeURIComponent(button.dataset.userId)}`,
      {method: 'DELETE'}
    );
    forgetRememberedUsername(username);
    refreshRememberedUsernames();
    await loadAdminUsers();
    showToast(`Аккаунт удалён. Очищено анализов: ${result.removed_analyses}.`);
  } catch (error) {
    button.disabled = false;
    showToast(error.message);
  }
});

function forgetRememberedUsername(username) {
  try {
    const savedUsernames = getRememberedUsernames().filter(
      saved => saved.toLowerCase() !== username.toLowerCase()
    );
    window.localStorage.setItem(
      REMEMBERED_USERS_KEY, JSON.stringify(savedUsernames)
    );
  } catch (error) {
    showToast('Не удалось очистить подсказку имени аккаунта в браузере.');
  }
}

elements['logout-button'].addEventListener('click', async () => {
  elements['logout-button'].disabled = true;
  try {
    await requestJson('/api/auth/logout', {method: 'POST'});
    authenticated = false;
    clearAccountData();
    elements['account-name'].textContent = '';
    elements['auth-password'].value = '';
    showAuthScreen();
    setAuthMode('login');
  } catch (error) {
    showToast(error.message);
  } finally {
    elements['logout-button'].disabled = false;
  }
});

refreshRememberedUsernames();
requestJson('/api/auth/me')
  .then(result => enterApplication(result.user))
  .catch(error => {
    if (error.status === 401) {
      showAuthScreen();
      return;
    }
    showAuthScreen('Не удалось подключиться к локальному backend.');
  });
