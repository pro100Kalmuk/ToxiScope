const state = {
  file: null,
  files: [],
  jobId: null,
  analysisName: '',
  pollTimer: null,
  page: 1,
  pageSize: 20,
  totalPages: 1,
  loadedMessages: 0,
  totalFilteredMessages: 0,
  messagesLoading: false,
  messagesAutoLoadBlocked: false,
  messageRequestId: 0,
  query: '',
  category: '',
  targetClass: '',
  selectedCategories: [],
  sort: 'original',
  sender: '',
  dateFrom: '',
  dateTo: '',
  minConfidence: 0,
  labels: [],
  labelSources: {},
  categoryThresholds: {},
  categoryThresholdMetadata: {},
  extremismTargetSummary: null,
  stats: null,
  historyPage: 1,
  historyTotalPages: 1,
  trainingTimer: null,
};
let authMode = 'login';
let authenticated = false;
const REMEMBERED_USERS_KEY = 'toxiscope.saved-usernames';
const THEME_STORAGE_KEY = 'toxiscope.theme';
const DESTRUCTIVE_FILTER = '__destructive__';
let currentTheme = 'light';

const elements = Object.fromEntries([
  'file-input', 'folder-input', 'folder-button',
  'drop-zone', 'selected-file', 'analyze-button', 'job-status',
  'model-name', 'results-section', 'result-caption', 'stat-total', 'stat-toxic',
  'stat-toxic-share', 'stat-confidence', 'stat-time', 'result-model',
  'category-chart', 'messages-count', 'messages-body', 'empty-results',
  'target-results-summary', 'target-evidence-list',
  'target-candidate-filter', 'target-candidate-count',
  'target-evidence-count', 'retry-target-analysis',
  'search-input', 'category-filter', 'page-label', 'load-more-messages',
  'message-sort', 'active-filter-bar', 'active-filter-title',
  'clear-active-filters', 'active-filter-chips', 'quick-category-filters',
  'confidence-filter', 'confidence-value', 'empty-results-reset',
  'target-result-filter', 'export-csv',
  'export-json', 'toast', 'sender-filter', 'date-from-filter',
  'date-to-filter', 'reset-filters', 'model-section-name',
  'destructive-chart', 'destructive-percentage', 'destructive-count',
  'destructive-found-share', 'destructive-clear-count', 'destructive-clear-share',
  'toxic-share-chart',
  'auth-screen', 'auth-form', 'auth-username', 'auth-password',
  'auth-title', 'auth-description', 'auth-submit', 'auth-message',
  'login-mode', 'register-mode', 'password-hint', 'app-shell',
  'account-name', 'logout-button', 'password-visibility-toggle',
  'account-avatar', 'breadcrumb-section',
  'remembered-accounts', 'manage-users-button', 'admin-users-section',
  'admin-users-list', 'close-users-button', 'history-list',
  'history-page-label', 'history-previous', 'history-next',
  'retention-days', 'save-retention', 'delete-all-analyses',
  'privacy-settings-status',
  'training-progress', 'training-status-title',
  'training-progress-label', 'training-progress-bar', 'training-checkpoint',
  'parsing-report', 'parsing-report-summary', 'parsing-report-stats',
  'parsing-report-issues',
  'manual-text-form', 'manual-text-input', 'manual-text-submit',
  'manual-text-status', 'voice-input-button', 'voice-input-label',
  'voice-input-status',
  'telegram-status', 'telegram-source-form', 'telegram-source-username',
  'telegram-source-add', 'telegram-public-source-list',
  'telegram-source-status', 'telegram-web-export-form',
  'telegram-web-export-username', 'telegram-web-export-limit',
  'telegram-web-export-button', 'telegram-web-export-status'
].map(id => [id, document.getElementById(id)]));
const navigationLinks = [...document.querySelectorAll('.nav-item[data-section]')];
const navigationViews = [...document.querySelectorAll('[data-workspace-view]')];
let activeViewId = null;

function categoryMatchDescription(match) {
  const source = {
    model: 'Модель',
    heuristic: 'Словарные правила',
    mixed: 'Модель и словарные правила'
  }[match.source] || 'Источник не указан';
  const threshold = Number.isFinite(Number(match.threshold))
    ? `Порог: ${(Number(match.threshold) * 100).toFixed(1)}%. `
    : '';
  const support = match.positive_support !== null
    && match.positive_support !== undefined
    && Number.isFinite(Number(match.positive_support))
    ? `Положительных примеров при калибровке: ${match.positive_support}. `
    : '';
  const status = match.threshold_status === 'heuristic_rule'
    ? 'Срабатывание правила — не статистически откалиброванная вероятность.'
    : match.threshold_status === 'low_support_internal_validation'
      ? 'Порог предварительный: мало размеченных примеров.'
      : match.threshold_status === 'internal_validation_provisional'
        ? 'Порог предварительный: внутренняя валидация, независимой проверки нет.'
        : match.threshold_status === 'binary_holdout_default'
          ? 'Порог общей токсичности; он не валидирует подкатегории.'
          : match.threshold_status === 'provisional_default'
            ? 'Используется временный порог по умолчанию.'
            : '';
  return `${source}. ${threshold}${support}${status}`.trim();
}

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add('visible');
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(
    () => elements.toast.classList.remove('visible'),
    4200
  );
}

function readThemePreference() {
  try {
    return window.localStorage.getItem(THEME_STORAGE_KEY) === 'dark'
      ? 'dark'
      : 'light';
  } catch (error) {
    console.warn('Could not read the saved theme preference.', error);
    showToast('Не удалось прочитать сохранённую тему; используется светлая.');
    return 'light';
  }
}

function applyTheme(theme, persist = false) {
  currentTheme = theme;
  document.documentElement.dataset.theme = theme;
  const isDark = theme === 'dark';
  for (const button of document.querySelectorAll('[data-theme-toggle]')) {
    button.setAttribute('aria-pressed', String(isDark));
    const label = isDark
      ? 'Переключить на светлую тему'
      : 'Переключить на тёмную тему';
    button.setAttribute('aria-label', label);
    button.title = label;
    button.querySelector('.theme-toggle-icon').textContent = isDark ? '☀' : '☾';
    button.querySelector('.theme-toggle-label').textContent = isDark
      ? 'Светлая тема'
      : 'Тёмная тема';
  }
  const themeColor = document.querySelector('meta[name="theme-color"]');
  if (themeColor) themeColor.content = isDark ? '#111521' : '#f5f6fa';
  if (persist) {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch (error) {
      console.error('Could not save the theme preference.', error);
      showToast('Тема изменена, но не сохранена в браузере.');
    }
  }
}

for (const button of document.querySelectorAll('[data-theme-toggle]')) {
  button.addEventListener('click', () => {
    applyTheme(currentTheme === 'dark' ? 'light' : 'dark', true);
  });
}
applyTheme(readThemePreference());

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

function selectFiles(fileList) {
  const selected = [...fileList];
  if (!selected.length) return;
  const supported = selected.filter(file =>
    ['html', 'json', 'csv', 'pdf', 'docx', 'txt'].includes(
      file.name.split('.').pop().toLowerCase()
    )
  );
  if (!supported.length) {
    showToast(
      'Не найдены Telegram HTML/JSON, CSV или документы PDF, DOCX, TXT.'
    );
    return;
  }
  const totalSize = supported.reduce((total, file) => total + file.size, 0);
  if (totalSize > 50 * 1024 * 1024) {
    showToast('Суммарный размер файлов превышает ограничение 50 МБ.');
    return;
  }
  if (supported.length > 500) {
    showToast('За один раз можно выбрать не более 500 файлов.');
    return;
  }
  state.files = supported;
  state.file = supported.length === 1 ? supported[0] : null;
  const firstName = supported[0].webkitRelativePath || supported[0].name;
  const selectionName = supported.length === 1
    ? firstName
    : `${supported.length} файлов · ${firstName.split('/')[0]}`;
  elements['selected-file'].textContent =
    `${selectionName} · ${(totalSize / (1024 * 1024)).toFixed(2)} МБ`;
  elements['drop-zone'].classList.add('has-file');
  elements['analyze-button'].disabled = false;
  setStatus('');
}

elements['file-input'].addEventListener('change', event => {
  selectFiles(event.target.files);
});
elements['folder-button'].addEventListener('click', () => {
  elements['folder-input'].click();
});
elements['folder-input'].addEventListener('change', event => {
  selectFiles(event.target.files);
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
  selectFiles(event.dataTransfer.files);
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

async function requestBlob(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(
      data.detail || `Ошибка сервера (${response.status})`
    );
    error.status = response.status;
    if (response.status === 401 && authenticated) {
      authenticated = false;
      clearAccountData();
      showAuthScreen('Сессия завершилась. Войдите снова.');
    }
    throw error;
  }
  return response;
}

async function startAnalysis() {
  if (!state.files.length) return false;
  state.query = '';
  state.category = '';
  state.targetClass = '';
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
    const isFolderSelection = state.files.some(file => file.webkitRelativePath);
    const uploadField = state.files.length > 1 || isFolderSelection
      ? 'files'
      : 'file';
    for (const file of state.files) {
      formData.append(
        uploadField,
        file,
        file.webkitRelativePath || file.name
      );
    }
    const job = await requestJson('/api/analyses', {
      method: 'POST',
      body: formData
    });
    state.jobId = job.id;
    state.page = 1;
    pollJob();
    return true;
  } catch (error) {
    setStatus('');
    elements['analyze-button'].disabled = false;
    showToast(error.message);
    return false;
  }
}
elements['analyze-button'].addEventListener('click', startAnalysis);

let speechRecognition = null;
let voiceTranscriptBeforeListening = '';
let voiceFinalTranscript = '';

function initVoiceInput() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    elements['voice-input-button'].disabled = true;
    elements['voice-input-status'].textContent =
      'Распознавание речи не поддерживается этим браузером.';
    return;
  }

  speechRecognition = new SpeechRecognition();
  speechRecognition.lang = 'ru-RU';
  speechRecognition.continuous = true;
  speechRecognition.interimResults = true;

  speechRecognition.onstart = () => {
    voiceTranscriptBeforeListening = elements['manual-text-input'].value;
    voiceFinalTranscript = '';
    elements['voice-input-button'].classList.add('listening');
    elements['voice-input-button'].setAttribute('aria-pressed', 'true');
    elements['voice-input-label'].textContent = 'Остановить запись';
    elements['voice-input-status'].textContent = 'Говорите — текст появится в поле.';
  };

  speechRecognition.onresult = event => {
    let interim = '';
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      const transcript = event.results[index][0].transcript.trim();
      if (event.results[index].isFinal) {
        if (transcript) voiceFinalTranscript = [voiceFinalTranscript, transcript]
          .filter(Boolean).join(' ').trim();
      } else {
        interim = [interim, transcript].filter(Boolean).join(' ').trim();
      }
    }
    const base = voiceTranscriptBeforeListening.trim();
    const spoken = [base, voiceFinalTranscript].filter(Boolean).join(base ? ' ' : '').trim();
    elements['manual-text-input'].value = [spoken, interim]
      .filter(Boolean).join(spoken ? ' ' : '').trim();
  };

  speechRecognition.onerror = event => {
    const messages = {
      'not-allowed': 'Доступ к микрофону запрещён или не выдан.',
      'audio-capture': 'Микрофон не найден или недоступен.',
      'network': 'Браузеру не удалось выполнить распознавание речи.',
      'no-speech': 'Речь не распознана. Попробуйте ещё раз.'
    };
    elements['voice-input-status'].textContent =
      messages[event.error] || `Ошибка распознавания речи: ${event.error}`;
  };

  speechRecognition.onend = () => {
    elements['voice-input-button'].classList.remove('listening');
    elements['voice-input-button'].setAttribute('aria-pressed', 'false');
    elements['voice-input-label'].textContent = 'Голосовой ввод';
  };

  elements['voice-input-button'].addEventListener('click', () => {
    if (elements['voice-input-button'].getAttribute('aria-pressed') === 'true') {
      speechRecognition.stop();
    } else {
      elements['manual-text-status'].textContent = '';
      try {
        speechRecognition.start();
      } catch (error) {
        elements['voice-input-status'].textContent =
          'Не удалось запустить распознавание речи.';
      }
    }
  });
}

initVoiceInput();

elements['manual-text-form'].addEventListener('submit', async event => {
  event.preventDefault();
  const button = elements['manual-text-submit'];
  const status = elements['manual-text-status'];
  const text = elements['manual-text-input'].value.trim();
  if (!text) {
    status.textContent = 'Вставьте текст для анализа.';
    return;
  }
  if (state.files.length > 0 && elements['analyze-button'].disabled) {
    status.textContent = 'Дождитесь завершения текущего анализа.';
    return;
  }

  button.disabled = true;
  status.textContent = '';
  try {
    selectFiles([
      new File([text], 'manual-text.txt', {type: 'text/plain'})
    ]);
    const started = await startAnalysis();
    if (started) {
      elements['manual-text-input'].value = '';
      status.textContent = 'Текст отправлен на анализ.';
    } else {
      status.textContent =
        'Не удалось запустить анализ. Проверьте уведомление и попробуйте снова.';
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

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
    state.labelSources = job.label_sources || {};
    state.categoryThresholds = job.category_thresholds || {};
    state.categoryThresholdMetadata =
      job.category_threshold_metadata || {};
    state.stats = job.stats;
    elements['results-section'].classList.remove('hidden');
    setNavigationAvailability('results-section', true);
    renderSummary(job);
    await loadMessages();
    loadAnalysisHistory().catch(error => showToast(error.message));
    setActiveView('results-section');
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
  if (!available && activeViewId === sectionId) {
    setActiveView('overview', {replaceHistory: true});
  }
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

function setActiveView(sectionId, options = {}) {
  const view = navigationViews.find(
    item => item.dataset.workspaceView === sectionId
  );
  const link = navigationLinks.find(
    item => item.dataset.section === sectionId
  );
  if (!view || !link || link.getAttribute('aria-disabled') === 'true') {
    return false;
  }

  for (const page of navigationViews) {
    const active = page === view;
    page.classList.toggle('view-hidden', !active);
    page.setAttribute('aria-hidden', String(!active));
  }
  activeViewId = sectionId;
  setActiveNavigation(sectionId);
  elements['breadcrumb-section'].textContent =
    link.querySelector('.nav-label').textContent.trim();

  const hash = `#${sectionId}`;
  if (options.updateHistory !== false && window.location.hash !== hash) {
    const method = options.replaceHistory ? 'replaceState' : 'pushState';
    window.history[method]({}, '', hash);
  }
  window.scrollTo({top: 0, behavior: 'smooth'});
  return true;
}

function activateViewFromLocation() {
  const sectionId = window.location.hash.slice(1);
  if (sectionId && setActiveView(sectionId, {updateHistory: false})) return;
  setActiveView('overview', {replaceHistory: true});
}

for (const link of navigationLinks) {
  link.addEventListener('click', event => {
    event.preventDefault();
    setActiveView(link.dataset.section);
  });
}
for (const link of document.querySelectorAll('[data-overview-section]')) {
  link.addEventListener('click', event => {
    event.preventDefault();
    setActiveView(link.dataset.overviewSection);
  });
}
window.addEventListener('popstate', activateViewFromLocation);
window.addEventListener('hashchange', activateViewFromLocation);

function formatNumber(value) {
  return new Intl.NumberFormat('ru-RU').format(Number(value || 0));
}

function targetClassLabel(label) {
  return {
    extremist_related_candidate: 'Экстремистски направленный контент',
    extremism_candidate: 'Экстремистски направленный контент · широкий сигнал',
    terrorism_candidate: 'Экстремистски направленный контент · терроризм',
    not_target: 'Не целевой материал'
  }[label] || 'Неизвестный класс';
}

function targetResultLabel(result) {
  const aggregate = result?.aggregate_class?.label;
  if (aggregate === 'extremist_related_candidate') {
    return targetClassLabel(aggregate);
  }
  if (
    result?.predicted_label === 'extremism_candidate'
    || result?.predicted_label === 'terrorism_candidate'
  ) {
    return targetClassLabel('extremist_related_candidate');
  }
  return targetClassLabel(result?.predicted_label);
}

function miwsSubtypeLabel(label) {
  return {
    propaganda: 'пропаганда',
    radicalization: 'радикализация',
    recruitment: 'рекрутинг'
  }[label] || 'подтип MIWS';
}

function aggregateCandidateCount(target) {
  const counts = target?.predicted_counts || {};
  const aggregateLabel = (
    target?.aggregate_label || 'extremist_related_candidate'
  );
  if (counts[aggregateLabel] !== undefined) {
    return Number(counts[aggregateLabel] || 0);
  }
  if (Object.prototype.hasOwnProperty.call(counts, 'terrorism_candidate')) {
    return Number(counts.extremism_candidate || 0)
      + Number(counts.terrorism_candidate || 0);
  }
  return Number(
    target?.candidate_count
      ?? counts.extremism_candidate
      ?? 0
  );
}

async function loadTelegramStatus() {
  const result = await requestJson('/api/telegram/status');
  const botMessages = {
    ready: `Конфигурация Telegram (${result.mode}): разрешено каналов ${result.allowed_channel_count}.`,
    not_configured: 'Telegram Bot API не настроен; очередь доступна вручную.',
    invalid_configuration: 'Telegram Bot API: проверьте настройки окружения.',
    owner_not_found: 'Telegram Bot API: локальный владелец не найден.'
  };
  elements['telegram-status'].textContent =
    `${botMessages[result.status] || 'Telegram Bot API: неизвестное состояние.'} `
    + `Публичных источников: ${result.public_source_count}. `
    + (
      result.public_parser_configured
        ? 'Фоновый MTProto-сбор настроен.'
        : 'Разовая HTML-выгрузка работает без API; фоновому MTProto-сбору нужны API ID/hash.'
    );
  elements['telegram-status'].dataset.status = result.status;
}

async function loadTelegramPublicSources() {
  const result = await requestJson('/api/telegram/sources');
  elements['telegram-public-source-list'].replaceChildren();
  if (!result.sources.length) {
    const empty = document.createElement('li');
    empty.className = 'telegram-source-empty';
    empty.textContent = 'Список пока пуст.';
    elements['telegram-public-source-list'].append(empty);
    return;
  }
  for (const source of result.sources) {
    const item = document.createElement('li');
    const label = document.createElement('span');
    label.textContent = `@${source.username}`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'telegram-source-remove';
    remove.dataset.sourceId = source.id;
    remove.textContent = 'Удалить';
    item.append(label, remove);
    elements['telegram-public-source-list'].append(item);
  }
}

elements['telegram-web-export-form'].addEventListener('submit', async event => {
  event.preventDefault();
  const button = elements['telegram-web-export-button'];
  const status = elements['telegram-web-export-status'];
  if (state.files.length > 0 && elements['analyze-button'].disabled) {
    status.textContent = 'Дождитесь завершения текущего анализа.';
    return;
  }
  const username = elements['telegram-web-export-username'].value
    .trim()
    .replace(/^@/, '')
    .toLowerCase();
  button.disabled = true;
  button.textContent = 'Загружаем…';
  status.textContent = '';
  try {
    const response = await requestBlob('/api/telegram/public-export', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        username: elements['telegram-web-export-username'].value.trim(),
        limit: Number(elements['telegram-web-export-limit'].value)
      })
    });
    const blob = await response.blob();
    const fileName = `telegram_${username}.html`;
    const count = response.headers.get('X-Telegram-Post-Count') || '?';
    const file = new File([blob], fileName, {type: 'text/html'});
    setActiveView('new-analysis');
    selectFiles([file]);
    setStatus(
      `HTML получен (${count} публикаций). Передаём файл на анализ…`,
      true
    );
    const started = await startAnalysis();
    if (!started) {
      setStatus(
        'HTML получен, но автоматический анализ не запустился. ' +
        'Файл оставлен выбранным — нажмите «Начать анализ».'
      );
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = 'Получить HTML и запустить анализ';
  }
});

elements['telegram-source-form'].addEventListener('submit', async event => {
  event.preventDefault();
  elements['telegram-source-add'].disabled = true;
  elements['telegram-source-status'].textContent = '';
  try {
    await requestJson('/api/telegram/sources', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username: elements['telegram-source-username'].value.trim()
      })
    });
    elements['telegram-source-username'].value = '';
    await loadTelegramPublicSources();
    await loadTelegramStatus();
    elements['telegram-source-status'].textContent =
      'Канал сохранён. Новые сообщения появятся после запуска сборщика.';
  } catch (error) {
    elements['telegram-source-status'].textContent = error.message;
  } finally {
    elements['telegram-source-add'].disabled = false;
  }
});

elements['telegram-public-source-list'].addEventListener('click', async event => {
  const button = event.target.closest('button[data-source-id]');
  if (!button) return;
  button.disabled = true;
  try {
    await requestJson(
      `/api/telegram/sources/${encodeURIComponent(button.dataset.sourceId)}`,
      { method: 'DELETE' }
    );
    await loadTelegramPublicSources();
    await loadTelegramStatus();
    elements['telegram-source-status'].textContent =
      'Канал удалён из списка источников.';
  } catch (error) {
    button.disabled = false;
    elements['telegram-source-status'].textContent = error.message;
  }
});

function updateDestructiveChartAccessibility() {
  const active = state.category === DESTRUCTIVE_FILTER;
  const count = elements['destructive-count'].textContent;
  const share = elements['destructive-percentage'].textContent;
  elements['destructive-chart'].setAttribute(
    'aria-label', active
      ? 'Сбросить фильтр токсичных сообщений'
      : count === '—'
        ? 'Показать сообщения с токсичными категориями'
        : `Показать сообщения с токсичными категориями: ${count} (${share})`
  );
  elements['destructive-chart'].setAttribute('aria-pressed', String(active));
}

function renderSummary(job) {
  const stats = job.stats || {};
  state.analysisName = job.filename || job.id || 'анализ';
  const distribution = stats.class_distribution || {};
  state.labelSources = job.label_sources || {};
  state.categoryThresholds = job.category_thresholds || {};
  state.categoryThresholdMetadata =
    job.category_threshold_metadata || {};
  const toxic = Number(stats.toxic_messages || 0);
  const total = Number(stats.processed_messages || 0);
  const destructiveShare = total
    ? Math.max(0, Math.min(100, (toxic / total) * 100))
    : 0;
  const meanConfidence = Number(stats.avg_confidence || 0);
  elements['result-caption'].textContent =
    `${job.filename} · ${formatNumber(stats.total_messages)} сообщений всего`;
  const parsing = stats.parsing_stats || {};
  const rejected = Number(parsing.rejected || 0);
  const errors = Number(parsing.errors || 0);
  const warnings = Number(parsing.warnings || 0);
  const issues = Array.isArray(parsing.issues) ? parsing.issues : [];
  elements['parsing-report-issues'].replaceChildren();
  elements['parsing-report'].open = false;
  elements['parsing-report'].classList.toggle(
    'hidden',
    rejected === 0 && errors === 0 && warnings === 0 && issues.length === 0
  );
  if (rejected || errors || warnings || issues.length) {
    elements['parsing-report-summary'].textContent =
      `Замечания при чтении экспорта: ошибок ${formatNumber(errors)}, ` +
      `предупреждений ${formatNumber(warnings)}` +
      (rejected ? `, отклонено ${formatNumber(rejected)}` : '');
    elements['parsing-report-stats'].textContent =
      `Файлов ${formatNumber(parsing.files_processed)}, ` +
      `кандидатов ${formatNumber(parsing.total_processed)}, ` +
      `сообщений принято ${formatNumber(parsing.total_messages)}, ` +
      `отклонено ${formatNumber(rejected)}, ошибок ${formatNumber(errors)}, ` +
      `предупреждений ${formatNumber(warnings)}.`;
    for (const issue of issues) {
      const item = document.createElement('li');
      item.textContent = `${issue.file}: ${issue.detail}`;
      elements['parsing-report-issues'].append(item);
    }
    if (parsing.issues_truncated) {
      const item = document.createElement('li');
      item.textContent = 'Показаны первые 100 замечаний.';
      elements['parsing-report-issues'].append(item);
    }
  }
  elements['stat-total'].textContent = formatNumber(total);
  elements['stat-toxic'].textContent = formatNumber(toxic);
  elements['stat-toxic-share'].textContent =
    `${total ? ((toxic / total) * 100).toFixed(1).replace('.', ',') : '0'}% от обработанных сообщений`;
  elements['stat-confidence'].textContent =
    `${(meanConfidence * 100).toFixed(1).replace('.', ',')}%`;
  elements['destructive-percentage'].textContent =
    `${destructiveShare.toFixed(1).replace('.', ',')}%`;
  elements['destructive-count'].textContent = formatNumber(toxic);
  elements['destructive-found-share'].textContent =
    `${destructiveShare.toFixed(1).replace('.', ',')}%`;
  elements['destructive-clear-count'].textContent =
    formatNumber(Math.max(0, total - toxic));
  elements['destructive-clear-share'].textContent =
    `${(total ? Math.max(0, 100 - destructiveShare) : 0).toFixed(1).replace('.', ',')}%`;
  updateDestructiveChartAccessibility();
  elements['stat-time'].textContent =
    `${Number(stats.processing_time_seconds || 0).toFixed(1).replace('.', ',')} с`;
  elements['result-model'].textContent = job.model || 'RuModernBERT';
  const targetSummary = job.extremism_target;
  state.extremismTargetSummary = targetSummary || null;
  const candidateCount = aggregateCandidateCount(targetSummary);
  elements['target-candidate-count'].textContent =
    targetSummary?.status === 'evaluated'
      ? formatNumber(candidateCount)
      : '—';
  elements['target-candidate-filter'].disabled =
    targetSummary?.status !== 'evaluated' || candidateCount === 0;
  elements['target-candidate-filter'].setAttribute(
    'aria-pressed',
    String(state.targetClass === 'extremist_related_candidate')
  );
  elements['target-result-filter'].value = state.targetClass;
  renderTargetSummary(job);
  renderCategories(distribution);
  renderQuickCategoryFilters(distribution);
  updateActiveFilterBar();
  renderToxicShareChart(destructiveShare);

  elements['category-filter'].replaceChildren();
  const allOption = document.createElement('option');
  allOption.value = '';
  allOption.textContent = 'Все категории';
  elements['category-filter'].append(allOption);
  const destructiveOption = document.createElement('option');
  destructiveOption.value = DESTRUCTIVE_FILTER;
  destructiveOption.textContent = 'Все деструктивные';
  elements['category-filter'].append(destructiveOption);
  for (const {label} of getCategoryEntries(distribution)) {
    const option = document.createElement('option');
    option.value = label;
    option.textContent = label;
    elements['category-filter'].append(option);
  }
  elements['category-filter'].value = state.category;
}

function renderTargetSummary(target) {
  const summary = elements['target-results-summary'];
  const evidenceList = elements['target-evidence-list'];
  const retryButton = elements['retry-target-analysis'];
  evidenceList.replaceChildren();
  summary.replaceChildren();
  const aggregateLabel = (
    target?.aggregate_label || 'extremist_related_candidate'
  );
  const counts = target?.predicted_counts || {};
  const candidateCount = aggregateCandidateCount(target);
  const hasSavedExamples = Array.isArray(target?.candidate_examples);
  const canRefresh = (
    !target
    || target.status === 'unavailable'
    || target.status === 'not_trained'
    || (
      target.status === 'evaluated'
      && candidateCount > 0
      && !hasSavedExamples
    )
  );
  retryButton.classList.toggle('hidden', !canRefresh);
  elements['target-evidence-count'].textContent =
    target?.status === 'evaluated'
      ? formatNumber(candidateCount)
      : '—';
  if (!target) {
    summary.textContent =
      'В сохранённом анализе нет расчёта целевого класса. Повторный запуск пересчитает его по сохранённым сообщениям.';
    return;
  }
  if (target.status === 'evaluated') {
    const supportedLabels = new Set(
      [
        ...(target.target_labels || Object.keys(counts)),
        aggregateLabel
      ]
    );
    const countSummary = [
      [aggregateLabel, 'экстремистски направленный контент'],
      ['extremism_candidate', 'кандидат: экстремизм'],
      ['terrorism_candidate', 'кандидат: терроризм'],
      ['not_target', 'не целевой материал']
    ]
      .filter(([label]) => supportedLabels.has(label))
      .map(([label, title]) =>
        `${title} — ${formatNumber(counts[label] || 0)}`
      )
      .join(', ');
    const sourceMacroF1 = target.source_held_out_test_macro_f1;
    const testMacroF1 = sourceMacroF1 === null ||
      sourceMacroF1 === undefined
      ? Number.NaN
      : Number(sourceMacroF1);
    const extremismF1 = Number(
      target.source_held_out_test_extremism_f1
    );
    const testMetric = Number.isFinite(testMacroF1)
      ? `Macro-F1 на отложенных источниках: ${testMacroF1.toFixed(3)}; ` +
        `F1 класса «экстремизм-кандидат»: ` +
        `${Number.isFinite(extremismF1) ? extremismF1.toFixed(3) : 'нет данных'}. `
      : 'Независимый тест на новых источниках не проводился. ';
    const benchmarkMacroF1 = target.benchmark_validation_macro_f1;
    const benchmarkMetric = benchmarkMacroF1 === null ||
      benchmarkMacroF1 === undefined
      ? 'Независимая метрика не указана. '
      : `Внутренний benchmark CV macro-F1: ` +
        `${Number(benchmarkMacroF1).toFixed(3)}; ` +
        'это не независимая оценка. ';
    const decisionThreshold = target.decision_threshold;
    const thresholdNote = decisionThreshold === null ||
      decisionThreshold === undefined
      ? ''
      : `Порог кандидата: ${Number(decisionThreshold).toFixed(2)}; ` +
        'score не является калиброванной вероятностью. ';
    const overview = document.createElement('p');
    overview.className = 'target-summary-overview';
    overview.textContent =
      `Обработано сообщений/фрагментов: ${
        formatNumber(target.records_evaluated)
      }. ${countSummary}.`;
    const metrics = document.createElement('details');
    metrics.className = 'target-model-details';
    const metricsHeading = document.createElement('summary');
    metricsHeading.textContent = 'Метрики и ограничения';
    const metricsText = document.createElement('p');
    const miws = target.miws_subtypes || {};
    const miwsCounts = miws.predicted_counts || {};
    const miwsNote = miws.status === 'evaluated'
      ? 'Подтипы MIWS среди кандидатов: ' +
        ['propaganda', 'radicalization', 'recruitment']
          .map(label =>
            `${miwsSubtypeLabel(label)} — ${
              formatNumber(miwsCounts[label] || 0)
            }`
          )
          .join(', ') +
        '. Это экспериментальные метки и требуют проверки. '
      : miws.status === 'unavailable'
        ? 'Модель подтипов MIWS недоступна; подтипы не рассчитаны. '
        : miws.status === 'not_applicable'
          ? 'В этом анализе нет агрегированных кандидатов для определения подтипов MIWS. '
          : 'Подтипы MIWS («пропаганда», «радикализация», «рекрутинг») пока ' +
            'не классифицируются: модель подтипов не обучена. ';
    metricsText.textContent =
      `${testMetric}${benchmarkMetric}${thresholdNote}${miwsNote}${
        target.disclaimer ||
        'Результат требует экспертной проверки и не является юридическим заключением.'
      }`;
    metrics.append(metricsHeading, metricsText);
    summary.append(overview, metrics);
    renderTargetEvidence(target, evidenceList);
    if (candidateCount > 0 && !target.candidate_examples?.length) {
      const note = document.createElement('p');
      note.className = 'target-evidence-note';
      note.textContent =
        'В этой сохранённой версии нет примеров для разбора. Нажмите «Повторить целевой анализ», чтобы пересчитать их по сохранённым сообщениям.';
      evidenceList.append(note);
    }
  } else if (target.status === 'not_trained') {
    summary.textContent =
      'Модель не обучена. Число кандидатов и объясняющие признаки не рассчитаны; ' +
      'MIWS-подтипы «пропаганда», «радикализация» и «рекрутинг» также пока ' +
      'не классифицируются.';
  } else if (target.status === 'unavailable') {
    const error = String(target.error || 'ошибка модели')
      .replace(/[.!?]+$/, '');
    summary.textContent =
      `Расчёт не завершён, число кандидатов недоступно. Причина: ${
        error
      }${target.error_type ? ` (${target.error_type})` : ''}.`;
  } else {
    summary.textContent =
      'Целевой классификатор не смог оценить сообщения. Число кандидатов не рассчитано.';
  }
}

function renderTargetEvidence(target, container) {
  const examples = Array.isArray(target.candidate_examples)
    ? target.candidate_examples
    : [];
  for (const example of examples) {
    const details = document.createElement('details');
    details.className = 'target-evidence-item';
    const heading = document.createElement('summary');
    const location = example.page ? ` · стр. ${example.page}` : '';
    const timestamp = example.timestamp ? ` · ${example.timestamp}` : '';
    const sender = typeof example.sender === 'string'
      && !/^(?:[a-f0-9]{32}|[a-f0-9-]{36})$/i.test(example.sender)
      ? example.sender
      : 'автор не указан';
    heading.textContent =
      `Сообщение #${example.index} · ${sender}${location}${timestamp}`;
    const excerpt = document.createElement('p');
    excerpt.className = 'target-evidence-text';
    const terms = Array.isArray(example.evidence_terms)
      ? example.evidence_terms
      : [];
    if (!terms.length) {
      excerpt.textContent =
        `${example.text_excerpt || ''} ` +
        '[Для этой модели объясняющие слова/фразы не рассчитаны.]';
    } else {
      appendEvidenceHighlights(
        excerpt,
        example.text_excerpt || '',
        terms
      );
    }
    details.append(heading, excerpt);
    container.append(details);
  }
  if (target.candidate_examples_truncated) {
    const note = document.createElement('p');
    note.className = 'target-evidence-note';
    note.textContent =
      'Показаны первые 8 примеров. Фильтр кандидатов показывает все найденные сообщения.';
    container.append(note);
  }
}

function appendEvidenceHighlights(container, text, evidenceTerms) {
  const terms = evidenceTerms
    .map(item => item?.term)
    .filter(term => typeof term === 'string' && term.length > 0)
    .sort((left, right) => right.length - left.length);
  const foldedText = text.toLocaleLowerCase();
  let cursor = 0;
  while (cursor < text.length) {
    let matchIndex = -1;
    let matchTerm = '';
    for (const term of terms) {
      const index = foldedText.indexOf(term.toLocaleLowerCase(), cursor);
      if (index >= 0 && (matchIndex < 0 || index < matchIndex)) {
        matchIndex = index;
        matchTerm = text.slice(index, index + term.length);
      }
    }
    if (matchIndex < 0) {
      container.append(document.createTextNode(text.slice(cursor)));
      break;
    }
    if (matchIndex > cursor) {
      container.append(
        document.createTextNode(text.slice(cursor, matchIndex))
      );
    }
    const mark = document.createElement('mark');
    mark.textContent = matchTerm;
    container.append(mark);
    cursor = matchIndex + matchTerm.length;
  }
}

const categoryColors = [
  '#8173ed', '#ef9d72', '#58b68a', '#65a5d9', '#c07bd5',
  '#e3b554', '#6bb5b0', '#e06b8d', '#8c9b57', '#d07b48', '#7a8bd2'
];
const svgNamespace = 'http://www.w3.org/2000/svg';

function getCategoryEntries(distribution) {
  return [...new Set([...state.labels, ...Object.keys(distribution)])]
    .map((label, index) => {
      const count = Number(distribution[label] || 0);
      return {
        label,
        count: Number.isFinite(count) ? Math.max(0, count) : 0,
        index
      };
    })
    .filter(entry => entry.count > 0)
    .sort((left, right) =>
      right.count - left.count || left.index - right.index
    );
}

function getCategoryShare(count) {
  const totalMessages = Number(state.stats?.processed_messages || 0);
  return totalMessages
    ? Math.max(0, Math.min(100, count / totalMessages * 100))
    : 0;
}

function activeFilterDescription() {
  const parts = [];
  if (state.category && state.category !== DESTRUCTIVE_FILTER) {
    parts.push(state.category.split(',').join(', '));
  } else if (state.category === DESTRUCTIVE_FILTER) {
    parts.push('Все деструктивные');
  }
  if (state.targetClass) {
    parts.push({
      extremist_related_candidate: 'Кандидаты целевого классификатора',
      not_target: 'Не целевой материал',
      not_evaluated: 'Целевой классификатор не оценивал'
    }[state.targetClass] || 'Целевой классификатор');
  }
  if (state.sender) parts.push(`Участник: ${state.sender}`);
  if (state.dateFrom) parts.push(`С даты: ${state.dateFrom}`);
  if (state.dateTo) parts.push(`По дату: ${state.dateTo}`);
  if (state.query) parts.push(`Поиск: «${state.query}»`);
  if (state.minConfidence > 0) {
    parts.push(`Уверенность от ${Math.round(state.minConfidence * 100)}%`);
  }
  if (state.sort !== 'original') {
    parts.push(
      state.sort === 'confidence_desc'
        ? 'Сначала уверенные'
        : 'Сначала менее уверенные'
    );
  }
  if (!parts.length) return 'Все сообщения';
  return parts.join(' · ');
}

function renderActiveFilterChips() {
  const container = elements['active-filter-chips'];
  container.replaceChildren();
  const addChip = (label, filter, value = '') => {
    const chip = document.createElement('button');
    chip.className = 'active-filter-chip';
    chip.type = 'button';
    chip.dataset.filter = filter;
    chip.dataset.value = value;
    chip.setAttribute('aria-label', `Снять фильтр: ${label}`);
    chip.textContent = `${label} ×`;
    container.append(chip);
  };
  if (state.category === DESTRUCTIVE_FILTER) {
    addChip('Все деструктивные', 'category');
  } else {
    for (const category of state.category.split(',').filter(Boolean)) {
      addChip(`Категория: ${category}`, 'category', category);
    }
  }
  const targetLabels = {
    extremist_related_candidate: 'Целевые кандидаты',
    not_target: 'Не целевой материал',
    not_evaluated: 'Не оценивалось'
  };
  if (state.targetClass) {
    addChip(
      targetLabels[state.targetClass] || 'Целевой классификатор',
      'target'
    );
  }
  if (state.sender) addChip(`Участник: ${state.sender}`, 'sender');
  if (state.dateFrom) addChip(`С даты: ${state.dateFrom}`, 'date-from');
  if (state.dateTo) addChip(`По дату: ${state.dateTo}`, 'date-to');
  if (state.query) addChip(`Поиск: ${state.query}`, 'query');
  if (state.minConfidence > 0) {
    addChip(
      `Уверенность от ${Math.round(state.minConfidence * 100)}%`,
      'confidence'
    );
  }
  if (state.sort !== 'original') {
    addChip(
      state.sort === 'confidence_desc'
        ? 'Сначала уверенные'
        : 'Сначала менее уверенные',
      'sort'
    );
  }
}

function updateActiveFilterBar(totalFiltered = null) {
  const title = elements['active-filter-title'];
  const clearButton = elements['clear-active-filters'];
  const description = activeFilterDescription();
  title.textContent = totalFiltered === null
    ? description
    : `${description} · ${formatNumber(totalFiltered)} сообщений`;
  clearButton.hidden = description === 'Все сообщения';
  elements['active-filter-bar'].classList.toggle(
    'active',
    description !== 'Все сообщения'
  );
  renderActiveFilterChips();
}

function renderQuickCategoryFilters(distribution) {
  const container = elements['quick-category-filters'];
  container.replaceChildren();
  const allButton = document.createElement('button');
  allButton.type = 'button';
  allButton.className = 'quick-filter-chip';
  allButton.dataset.category = '';
  allButton.textContent = 'Все';
  allButton.setAttribute(
    'aria-pressed',
    String(!state.category)
  );
  container.append(allButton);
  for (const entry of getCategoryEntries(distribution)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'quick-filter-chip';
    button.dataset.category = entry.label;
    button.textContent = `${entry.label} · ${formatNumber(entry.count)}`;
    button.setAttribute(
      'aria-pressed',
      String(
        state.category
        && state.category.split(',').includes(entry.label)
      )
    );
    container.append(button);
  }
  const targetSummary = state.extremismTargetSummary;
  if (targetSummary?.status === 'evaluated') {
    const candidateCount = aggregateCandidateCount(targetSummary);
    if (candidateCount === 0) return;
    const targetButton = document.createElement('button');
    targetButton.type = 'button';
    targetButton.className = 'quick-filter-chip target-quick-filter-chip';
    targetButton.dataset.targetClass = 'extremist_related_candidate';
    targetButton.textContent =
      `${targetClassLabel('extremist_related_candidate')} · ${formatNumber(candidateCount)}`;
    targetButton.disabled = candidateCount === 0;
    targetButton.setAttribute(
      'aria-pressed',
      String(state.targetClass === 'extremist_related_candidate')
    );
    targetButton.setAttribute(
      'aria-label',
      `Показать экстремистски направленный контент: ${formatNumber(candidateCount)} сообщений`
    );
    container.append(targetButton);
  }
}

function scrollToMessages() {
  const panel = document.querySelector('.messages-panel');
  if (!panel) return;
  panel.scrollIntoView({behavior: 'smooth', block: 'start'});
}

function appendHighlightedText(container, text, query) {
  const normalizedQuery = String(query || '').trim();
  if (!normalizedQuery) {
    container.textContent = text;
    return;
  }
  const lowerText = text.toLocaleLowerCase();
  const lowerQuery = normalizedQuery.toLocaleLowerCase();
  let cursor = 0;
  let matchIndex = lowerText.indexOf(lowerQuery);
  while (matchIndex >= 0) {
    if (matchIndex > cursor) {
      container.append(document.createTextNode(text.slice(cursor, matchIndex)));
    }
    const mark = document.createElement('mark');
    mark.textContent = text.slice(
      matchIndex,
      matchIndex + normalizedQuery.length
    );
    container.append(mark);
    cursor = matchIndex + normalizedQuery.length;
    matchIndex = lowerText.indexOf(lowerQuery, cursor);
  }
  if (cursor < text.length) {
    container.append(document.createTextNode(text.slice(cursor)));
  }
}

function renderCategories(distribution) {
  const entries = getCategoryEntries(distribution);
  elements['category-chart'].replaceChildren();
  for (const entry of entries) {
    const {label, count} = entry;
    const share = getCategoryShare(count);
    const row = document.createElement('button');
    row.className = 'category-row';
    row.type = 'button';
    row.dataset.category = label;
    row.setAttribute('aria-pressed', String(state.category === label));
    row.setAttribute(
      'aria-label',
      `Показать сообщения категории ${label}: ${formatNumber(count)}, ` +
      `${share.toFixed(1).replace('.', ',')}% от обработанных`
    );
    const meta = document.createElement('span');
    meta.className = 'category-meta';
    const name = document.createElement('span');
    name.className = 'category-name';
    name.textContent = label;
    name.style.setProperty(
      '--category-color',
      categoryColors[entry.index % categoryColors.length]
    );
    const source = document.createElement('span');
    source.className = 'category-source';
    source.dataset.source = state.labelSources[label] || 'unknown';
    source.textContent = {
      model: 'Модель',
      heuristic: 'Ключевые слова',
      mixed: 'Модель + правила',
      derived: 'Вычисляется',
      unknown: 'Тип не сохранён'
    }[source.dataset.source];
    const threshold = state.categoryThresholds[label];
    const thresholdMetadata = state.categoryThresholdMetadata[label] || {};
    if (Number.isFinite(Number(threshold))) {
      source.textContent += ` · порог ${(Number(threshold) * 100).toFixed(0)}%`;
      source.title = categoryMatchDescription({
        source: source.dataset.source,
        threshold,
        ...thresholdMetadata
      });
    }
    meta.append(name, source);
    const track = document.createElement('div');
    track.className = 'category-track';
    const bar = document.createElement('div');
    bar.className = 'category-bar';
    bar.style.width = `${share}%`;
    bar.style.background =
      categoryColors[entry.index % categoryColors.length];
    track.append(bar);
    const value = document.createElement('span');
    value.className = 'category-count';
    value.textContent = formatNumber(count);
    const shareValue = document.createElement('span');
    shareValue.className = 'category-share';
    shareValue.textContent = `${share.toFixed(1).replace('.', ',')}%`;
    row.append(meta, track, value, shareValue);
    elements['category-chart'].append(row);
  }
  const targetSummary = state.extremismTargetSummary;
  const candidateCount = targetSummary?.status === 'evaluated'
    ? aggregateCandidateCount(targetSummary)
    : 0;
  if (!entries.length && candidateCount === 0) {
    const emptyState = document.createElement('p');
    emptyState.className = 'category-chart-empty';
    emptyState.textContent =
      'В этом анализе нет классов с найденными сообщениями.';
    elements['category-chart'].append(emptyState);
  }
  if (targetSummary?.status !== 'evaluated' || candidateCount === 0) return;

  const share = getCategoryShare(candidateCount);
  const row = document.createElement('button');
  row.className = 'category-row target-category-row';
  row.type = 'button';
  row.dataset.targetClass = 'extremist_related_candidate';
  row.disabled = candidateCount === 0;
  row.setAttribute(
    'aria-pressed',
    String(state.targetClass === 'extremist_related_candidate')
  );
  row.setAttribute(
    'aria-label',
    `Показать экстремистски направленный контент: ${formatNumber(candidateCount)}, ` +
    `${share.toFixed(1).replace('.', ',')}% от обработанных`
  );
  const meta = document.createElement('span');
  meta.className = 'category-meta';
  const name = document.createElement('span');
  name.className = 'category-name';
  name.textContent = 'Экстремистски направленный контент';
  name.style.setProperty('--category-color', '#c56b47');
  const source = document.createElement('span');
  source.className = 'category-source';
  source.dataset.source = 'target';
  source.textContent = 'Целевой классификатор · кандидатский сигнал';
  meta.append(name, source);
  const track = document.createElement('div');
  track.className = 'category-track';
  const bar = document.createElement('div');
  bar.className = 'category-bar';
  bar.style.width = `${share}%`;
  bar.style.background = '#c56b47';
  track.append(bar);
  const value = document.createElement('span');
  value.className = 'category-count';
  value.textContent = formatNumber(candidateCount);
  const shareValue = document.createElement('span');
  shareValue.className = 'category-share';
  shareValue.textContent = `${share.toFixed(1).replace('.', ',')}%`;
  row.append(meta, track, value, shareValue);
  elements['category-chart'].append(row);
}

function renderToxicShareChart(share) {
  const chart = elements['toxic-share-chart'];
  chart.replaceChildren();

  const center = 110;
  const radius = 82;
  const circumference = 2 * Math.PI * radius;
  const defs = document.createElementNS(svgNamespace, 'defs');
  const gradient = document.createElementNS(svgNamespace, 'linearGradient');
  gradient.setAttribute('id', 'toxic-share-gradient');
  gradient.setAttribute('x1', '0');
  gradient.setAttribute('y1', '1');
  gradient.setAttribute('x2', '1');
  gradient.setAttribute('y2', '0');
  for (const [offset, color] of [
    ['0%', '#7667e8'],
    ['100%', '#e58e63']
  ]) {
    const stop = document.createElementNS(svgNamespace, 'stop');
    stop.setAttribute('offset', offset);
    stop.setAttribute('stop-color', color);
    gradient.append(stop);
  }
  defs.append(gradient);
  chart.append(defs);

  const track = document.createElementNS(svgNamespace, 'circle');
  track.setAttribute('class', 'toxic-share-track');
  track.setAttribute('cx', String(center));
  track.setAttribute('cy', String(center));
  track.setAttribute('r', String(radius));
  track.setAttribute('stroke-width', '16');
  chart.append(track);

  if (share <= 0) return;

  const progress = document.createElementNS(svgNamespace, 'circle');
  progress.setAttribute('class', 'toxic-share-progress');
  progress.setAttribute('cx', String(center));
  progress.setAttribute('cy', String(center));
  progress.setAttribute('r', String(radius));
  progress.setAttribute('stroke-width', '16');
  progress.setAttribute('stroke', 'url(#toxic-share-gradient)');
  progress.setAttribute(
    'stroke-dasharray',
    `${circumference * share / 100} ${circumference}`
  );
  progress.setAttribute('transform', `rotate(-90 ${center} ${center})`);
  chart.append(progress);
}

elements['category-chart'].addEventListener('click', event => {
  const targetRow = event.target.closest('.category-row[data-target-class]');
  if (targetRow) {
    const targetClass = targetRow.dataset.targetClass;
    state.targetClass = state.targetClass === targetClass ? '' : targetClass;
    elements['target-result-filter'].value = state.targetClass;
    elements['target-candidate-filter'].setAttribute(
      'aria-pressed',
      String(state.targetClass === 'extremist_related_candidate')
    );
    renderCategories(state.stats?.class_distribution || {});
    renderQuickCategoryFilters(state.stats?.class_distribution || {});
    handleFilterChange(true);
    return;
  }
  const row = event.target.closest('.category-row[data-category]');
  if (!row) return;
  state.category = state.category === row.dataset.category ? '' : row.dataset.category;
  state.selectedCategories = state.category
    ? state.category.split(',')
    : [];
  elements['category-filter'].value = state.category;
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  state.page = 1;
  loadMessages().catch(error => showToast(error.message));
  window.setTimeout(scrollToMessages, 220);
});

elements['quick-category-filters'].addEventListener('click', event => {
  const button = event.target.closest('.quick-filter-chip');
  if (!button) return;
  if (button.dataset.targetClass) {
    state.targetClass =
      state.targetClass === button.dataset.targetClass
        ? ''
        : button.dataset.targetClass;
    elements['target-result-filter'].value = state.targetClass;
    elements['target-candidate-filter'].setAttribute(
      'aria-pressed',
      String(state.targetClass === 'extremist_related_candidate')
    );
    renderCategories(state.stats?.class_distribution || {});
    renderQuickCategoryFilters(state.stats?.class_distribution || {});
    handleFilterChange(true);
    return;
  }
  const category = button.dataset.category;
  if (!category) {
    state.category = '';
    state.selectedCategories = [];
  } else {
    const selected = new Set(
      state.category && state.category !== DESTRUCTIVE_FILTER
        ? state.category.split(',')
        : []
    );
    if (selected.has(category)) {
      selected.delete(category);
    } else {
      selected.add(category);
    }
    state.selectedCategories = [...selected];
    state.category = state.selectedCategories.join(',');
  }
  elements['category-filter'].value =
    state.selectedCategories.length === 1
      ? state.selectedCategories[0]
      : '';
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  handleFilterChange(true);
});
elements['target-result-filter'].addEventListener('change', () => {
  state.targetClass = elements['target-result-filter'].value;
  elements['target-candidate-filter'].setAttribute(
    'aria-pressed',
    String(state.targetClass === 'extremist_related_candidate')
  );
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  handleFilterChange(true);
});

elements['destructive-chart'].addEventListener('click', () => {
  state.category = state.category === DESTRUCTIVE_FILTER ? '' : DESTRUCTIVE_FILTER;
  state.selectedCategories = [];
  elements['category-filter'].value = state.category;
  updateDestructiveChartAccessibility();
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  state.page = 1;
  loadMessages().catch(error => showToast(error.message));
  window.setTimeout(scrollToMessages, 220);
});

function createCell(text, className = '') {
  const cell = document.createElement('td');
  if (className) cell.className = className;
  cell.textContent = text;
  return cell;
}

function updateMessagesLoadControl() {
  const button = elements['load-more-messages'];
  const remaining = Math.max(
    0,
    state.totalFilteredMessages - state.loadedMessages
  );
  const hasMore = state.page < state.totalPages && remaining > 0;
  button.hidden = !hasMore && !state.messagesLoading;
  button.disabled = state.messagesLoading || !hasMore;
  button.textContent = state.messagesLoading
    ? 'Загружаем…'
    : `Показать ещё ${Math.min(state.pageSize, remaining)}`;
}

function renderMessages(messages, result, {append = false} = {}) {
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
  if (!append) elements['messages-body'].replaceChildren();
  state.loadedMessages = append
    ? state.loadedMessages + messages.length
    : messages.length;
  state.page = result.page;
  state.totalPages = result.total_pages;
  state.totalFilteredMessages = result.total_filtered;
  elements['empty-results'].classList.toggle(
    'hidden',
    state.loadedMessages > 0
  );
  elements['messages-count'].textContent =
    `${formatNumber(result.total_filtered)} сообщений · порог ${Math.round(result.min_confidence * 100)}%`;
  updateActiveFilterBar(result.total_filtered);
  elements['page-label'].textContent =
    `Показано ${formatNumber(state.loadedMessages)} из ${formatNumber(result.total_filtered)} сообщений`;
  updateMessagesLoadControl();

  for (const message of messages) {
    const row = document.createElement('tr');
    const text = document.createElement('td');
    text.className = 'message-cell';
    const messageText = document.createElement('div');
    messageText.className = 'message-preview';
    if (state.query) {
      appendHighlightedText(messageText, message.text || '—', state.query);
    } else {
      messageText.textContent = message.text || '—';
    }
    messageText.title = message.text || '';
    const detailsButton = document.createElement('button');
    detailsButton.className = 'message-details-toggle';
    detailsButton.type = 'button';
    detailsButton.setAttribute('aria-expanded', 'false');
    detailsButton.textContent = 'Подробнее';
    text.append(messageText, detailsButton);
    const author = createCell(message.sender || 'Неизвестный', 'author-cell');
    const categoryCell = document.createElement('td');
    const categoryPills = document.createElement('div');
    categoryPills.className = 'category-pills';
    const primaryPill = document.createElement('span');
    primaryPill.className =
      `category-pill${message.prediction === 'Не токсичность' ? ' neutral' : ''}`;
    primaryPill.textContent = message.prediction;
    categoryPills.append(primaryPill);
    for (const match of message.category_matches || []) {
      if (match.label === message.prediction) continue;
      const additionalPill = document.createElement('span');
      additionalPill.className = 'category-pill additional';
      additionalPill.textContent = match.label;
      additionalPill.title = categoryMatchDescription(match);
      categoryPills.append(additionalPill);
    }
    categoryCell.append(categoryPills);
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
    const targetCell = document.createElement('td');
    targetCell.className = 'target-signal-cell';
    const target = message.extremism_target;
    const targetResult = target?.result;
    if (target?.status === 'target_prediction' && targetResult) {
      const targetPill = document.createElement('span');
      targetPill.className = 'target-label-pill';
      targetPill.textContent = targetResultLabel(targetResult);
      targetCell.append(targetPill);
      const subtype = target?.miws_subtypes?.result?.predicted_subtype;
      if (subtype) {
        const subtypePill = document.createElement('span');
        subtypePill.className = 'target-subtype-pill';
        subtypePill.textContent = miwsSubtypeLabel(subtype);
        targetCell.append(subtypePill);
      }
    } else {
      targetCell.textContent = target?.status === 'not_trained'
        ? 'Не обучен'
        : target?.status === 'unavailable'
          ? 'Недоступен'
          : target?.status === 'not_evaluated'
            ? 'Нет текста'
            : 'Не оценивался';
    }
    row.append(
      text,
      author,
      categoryCell,
      confidenceCell,
      targetCell
    );
    elements['messages-body'].append(row);

    const detailsRow = document.createElement('tr');
    detailsRow.className = 'message-details-row';
    detailsRow.hidden = true;
    const detailsCell = document.createElement('td');
    detailsCell.colSpan = 5;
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
    const targetClassificationCard = document.createElement('section');
    const hasTargetPrediction =
      target?.status === 'target_prediction' && Boolean(targetResult);
    const isTargetCandidate = Boolean(
      hasTargetPrediction && (
        targetResult.aggregate_class?.candidate === true
        || targetResult.predicted_label === 'extremism_candidate'
        || targetResult.predicted_label === 'terrorism_candidate'
      )
    );
    targetClassificationCard.className =
      `target-classification-card ${
        !hasTargetPrediction
          ? 'unassessed'
          : isTargetCandidate
            ? 'candidate'
            : 'not-target'
      }`;
    const targetHeading = document.createElement('h4');
    targetHeading.textContent = 'Экстремистски направленный контент';
    const targetLabel = document.createElement('strong');
    targetLabel.className = 'target-classification-label';
    const unassessedLabels = {
      not_trained: 'Не оценивалось — модель не обучена',
      unavailable: 'Не оценивалось — модель недоступна',
      not_evaluated: 'Не оценивалось — нет текста'
    };
    targetLabel.textContent = isTargetCandidate
      ? `Кандидатский сигнал: ${targetResultLabel(targetResult)}`
      : hasTargetPrediction
        ? targetResultLabel(targetResult)
        : unassessedLabels[target?.status] || 'Не оценивалось';
    const targetDescription = document.createElement('p');
    targetDescription.textContent = isTargetCandidate
      ? 'Кандидатский сигнал модели; проверьте контекст и подтвердите результат вручную.'
      : hasTargetPrediction
        ? 'Модель не отнесла текст к целевому классу; это не экспертная или юридическая оценка.'
        : 'Для этого сообщения нет результата целевого классификатора.';
    targetClassificationCard.append(
      targetHeading,
      targetLabel,
      targetDescription
    );
    const predictedScore =
      targetResult?.scores?.[targetResult.predicted_label];
    if (typeof predictedScore === 'number' && Number.isFinite(predictedScore)) {
      const score = document.createElement('span');
      score.className = 'target-classification-score';
      score.textContent =
        `Оценка выбранного класса модели: ${(predictedScore * 100).toFixed(1).replace('.', ',')}%`;
      targetClassificationCard.append(score);
    }
    details.append(detailsHeader, targetClassificationCard);
    const matchesHeading = document.createElement('div');
    matchesHeading.className = 'details-probabilities-heading';
    matchesHeading.textContent = 'Дополнительные категории';
    const matchesList = document.createElement('div');
    matchesList.className = 'category-match-list';
    const categoryMatches = message.category_matches || [];
    if (categoryMatches.length) {
      for (const match of categoryMatches) {
        const matchItem = document.createElement('div');
        matchItem.className = 'category-match-item';
        const matchLabel = document.createElement('span');
        matchLabel.textContent = match.label;
        const matchValue = document.createElement('strong');
        matchValue.textContent = match.source === 'heuristic'
          ? 'По правилу'
          : `${(Number(match.probability) * 100).toFixed(1).replace('.', ',')}%`;
        matchItem.append(matchLabel, matchValue);
        matchItem.title = categoryMatchDescription(match);
        matchesList.append(matchItem);
      }
    } else {
      const noMatches = document.createElement('p');
      noMatches.className = 'category-match-empty';
      noNo matches found for other categories.';
      matchesList.append(noMatches);
    }
    const probabilitiesHeading = document.createElement('div');
    probabilitiesHeading.className = 'details-probabilities-heading';
    probabilitiesHeading.textContent =
      'Оценки модели (метки могут пересекаться; правила показаны отдельно)';
    const probabilityList = document.createElement('div');
    probabilityList.className = 'probability-list';
    const probabilities = Object.entries(message.probabilities || {})
      .filter(([label]) => state.labelSources[label] !== 'heuristic')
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
    details.append(matchesHeading, matchesList);
    const fullTextHeading = document.createElement('div');
    fullTextHeading.className = 'details-probabilities-heading';
    fullTextHeading.textContent = 'Полный текст сообщения';
    const fullText = document.createElement('p');
    fullText.className = 'message-full-text';
    fullText.textContent = message.text || '—';
    details.append(fullTextHeading, fullText);
    if (Array.isArray(targetResult?.evidence_terms) &&
        targetResult.evidence_terms.length) {
      const evidence = document.createElement('p');
      evidence.className = 'target-message-evidence';
      evidence.textContent =
        `Фразы, повлиявшие на сигнал модели: ${
          targetResult.evidence_terms.map(item => item.term).join(', ')
        }. Это признаки модели, а не доказательство.`;
      details.append(evidence);
    }
    const lexiconSignal = targetResult?.lexicon_signal;
    if (lexiconSignal) {
      const lexiconEvidence = document.createElement('p');
      lexiconEvidence.className = 'target-message-lexicon';
      const matchedTerms = [
        ...(lexiconSignal.topic_matches || []),
        ...(lexiconSignal.endorsement_matches || [])
      ];
      const contextTerms = lexiconSignal.context_matches || [];
      const signalText = lexiconSignal.candidate_signal
        ? 'есть словарный сигнал'
        : 'недостаточно совпадений для сигнала';
      const matchedText = matchedTerms.length
        ? `Совпадения: ${matchedTerms.join(', ')}.`
        : '';
      const contextText = contextTerms.length
        ? `Контекстные маркеры: ${contextTerms.join(', ')}.`
        : '';
      lexiconEvidence.textContent =
        `Словарь для ручной проверки: ${signalText}. ` +
        `${matchedText} ${contextText} ` +
        'Он не меняет метку модели и не является доказательством.';
      details.append(lexiconEvidence);
    }
    const authorStance = targetResult?.author_stance ||
      message.author_stance;
    if (authorStance) {
      const stanceEvidence = document.createElement('p');
      stanceEvidence.className = 'target-message-lexicon';
      stanceEvidence.textContent =
        `Позиция автора: ${authorStance.label_ru}. `;
      if (authorStance.quote_detected) {
        stanceEvidence.textContent += 'Обнаружено цитирование или ссылка на чужое высказывание. ';
      }
      if (authorStance.evidence) {
        stanceEvidence.textContent += `Основание эвристики: ${authorStance.evidence}. `;
      }
      stanceEvidence.textContent +=
        'Эвристика не определяет автоматически отношение автора к преступлению; она только помогает оператору учитывать поддержку, защиту, цитирование или нейтральный фон.';
      details.append(stanceEvidence);
    }
    if (targetResult?.source === 'uploaded_csv_metadata') {
      const csvReference = document.createElement('p');
      csvReference.className = 'target-message-lexicon';
      const syntheticPrediction =
        targetResult.synthetic_model_prediction || 'нет в CSV';
      const syntheticScore = targetResult.synthetic_model_score;
      const scoreText = syntheticScore !== null &&
        syntheticScore !== undefined &&
        syntheticScore !== ''
        ? `; synthetic score: ${syntheticScore}`
        : '';
      csvReference.textContent =
        `Справочный результат из загруженного CSV: benchmark — ` +
        `${targetResultLabel(targetResult)}; synthetic — ` +
        `${syntheticPrediction}${scoreText}. ` +
        'Не является заново обученной моделью на загруженном файле.';
      details.append(csvReference);
    }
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

async function loadMessages({page = 1, append = false} = {}) {
  if (!state.jobId) return;
  const requestId = ++state.messageRequestId;
  const requestedJobId = state.jobId;
  state.messagesLoading = true;
  if (!append) state.messagesAutoLoadBlocked = false;
  updateMessagesLoadControl();
  const params = new URLSearchParams({
    page,
    page_size: state.pageSize,
    query: state.query,
    category: state.category === DESTRUCTIVE_FILTER ? '' : state.category,
    target_class: state.targetClass,
    destructive_only: String(state.category === DESTRUCTIVE_FILTER),
    sender: state.sender,
    min_confidence: state.minConfidence,
    sort: state.sort
  });
  if (state.dateFrom) params.set('date_from', state.dateFrom);
  if (state.dateTo) params.set('date_to', state.dateTo);
  try {
    const result = await requestJson(
      `/api/analyses/${requestedJobId}?${params}`
    );
    if (
      requestId !== state.messageRequestId
      || requestedJobId !== state.jobId
    ) return;
    renderMessages(result.messages, result, {append});
  } catch (error) {
    if (requestId === state.messageRequestId && append) {
      state.messagesAutoLoadBlocked = true;
    }
    throw error;
  } finally {
    if (requestId === state.messageRequestId) {
      state.messagesLoading = false;
      updateMessagesLoadControl();
    }
  }
}

async function loadNextMessages(manual = false) {
  if (
    !state.jobId
    || state.messagesLoading
    || state.page >= state.totalPages
    || state.loadedMessages >= state.totalFilteredMessages
    || (state.messagesAutoLoadBlocked && !manual)
  ) return;
  if (manual) state.messagesAutoLoadBlocked = false;
  return loadMessages({page: state.page + 1, append: true});
}

function formatHistoryDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString('ru-RU');
}

function renderAnalysisHistory(analyses) {
  elements['history-list'].replaceChildren();
  if (!analyses.length) {
    const empty = document.createElement('p');
    empty.className = 'history-empty';
    empty.textContent = 'Завершённых анализов пока нет.';
    elements['history-list'].append(empty);
    return;
  }
  for (const analysis of analyses) {
    const row = document.createElement('article');
    row.className = 'history-row';
    const details = document.createElement('div');
    details.className = 'history-meta';
    const filename = document.createElement('strong');
    filename.textContent = analysis.filename;
    const summary = document.createElement('span');
    const messageCount = analysis.stats?.processed_messages ?? 0;
    const destructivePercent = analysis.stats?.destructive_percentage ?? 0;
    summary.textContent =
      `${messageCount} сообщений · ${Number(destructivePercent).toFixed(1)}% деструктивных · ${analysis.model}`;
    const timestamp = document.createElement('time');
    timestamp.dateTime = analysis.completed_at;
    timestamp.textContent = formatHistoryDate(analysis.completed_at);
    details.append(filename, summary, timestamp);

    const actions = document.createElement('div');
    actions.className = 'history-actions';
    const openButton = document.createElement('button');
    openButton.className = 'history-open';
    openButton.type = 'button';
    openButton.dataset.analysisId = analysis.id;
    openButton.textContent = 'Открыть';
    const deleteButton = document.createElement('button');
    deleteButton.className = 'history-delete';
    deleteButton.type = 'button';
    deleteButton.dataset.analysisId = analysis.id;
    deleteButton.textContent = 'Удалить';
    actions.append(openButton, deleteButton);
    row.append(details, actions);
    elements['history-list'].append(row);
  }
}

async function loadAnalysisHistory() {
  const result = await requestJson(
    `/api/analyses?page=${state.historyPage}&page_size=10`
  );
  state.historyTotalPages = result.total_pages;
  elements['history-page-label'].textContent =
    `${result.page} / ${result.total_pages}`;
  elements['history-previous'].disabled = result.page <= 1;
  elements['history-next'].disabled = result.page >= result.total_pages;
  renderAnalysisHistory(result.analyses);
}

async function loadPrivacySettings() {
  const settings = await requestJson('/api/privacy/settings');
  elements['retention-days'].value = String(settings.retention_days);
}

async function loadTrainingStatus() {
  const status = await requestJson('/api/training/status');
  elements['training-progress'].classList.remove('hidden');
  const titles = {
    preparing: 'Подготовка обучающей выборки…',
    running: 'Модель обучается',
    evaluating: 'Оценка модели и сохранение результатов…',
    completed: 'Обучение завершено',
    failed: 'Обучение завершилось с ошибкой',
    unknown: 'Прогресс обучения недоступен'
  };
  elements['training-status-title'].textContent =
    titles[status.status] || 'Неизвестное состояние обучения';
  if (status.status === 'unknown') {
    elements['training-progress-label'].textContent = status.message;
    elements['training-checkpoint'].textContent = '';
    elements['training-progress-bar'].style.width = '0%';
    return;
  }
  const total = Number(status.total_steps);
  const current = Number(status.global_step);
  const percent = total > 0
    ? Math.max(0, Math.min(100, current / total * 100))
    : 0;
  elements['training-progress-label'].textContent = total > 0
    ? `Шаг ${current.toLocaleString('ru-RU')} / ${total.toLocaleString('ru-RU')} · ${percent.toFixed(1)}%`
    : status.phase === 'preparing' ? 'Подготовка данных' : '';
  elements['training-progress-bar'].style.width = `${percent}%`;
  const details = [];
  if (status.output_dir) {
    details.push(`Результат: ${status.output_dir.split(/[\\/]/).pop()}`);
  }
  if (status.last_checkpoint) {
    details.push(`Последний checkpoint: ${status.last_checkpoint.split(/[\\/]/).pop()}`);
  }
  if (status.error) details.push(`Ошибка: ${status.error}`);
  if (status.age_seconds > 60) {
    details.push(`Нет обновлений ${Math.floor(status.age_seconds / 60)} мин.`);
  }
  elements['training-checkpoint'].textContent = details.join(' · ');
  if (['completed', 'failed'].includes(status.status) && state.trainingTimer) {
    window.clearInterval(state.trainingTimer);
    state.trainingTimer = null;
  }
}

elements['history-previous'].addEventListener('click', () => {
  if (state.historyPage <= 1) return;
  state.historyPage -= 1;
  loadAnalysisHistory().catch(error => showToast(error.message));
});
elements['history-next'].addEventListener('click', () => {
  if (state.historyPage >= state.historyTotalPages) return;
  state.historyPage += 1;
  loadAnalysisHistory().catch(error => showToast(error.message));
});
elements['save-retention'].addEventListener('click', async () => {
  const button = elements['save-retention'];
  button.disabled = true;
  elements['privacy-settings-status'].textContent = '';
  try {
    const result = await requestJson('/api/privacy/settings', {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        retention_days: Number(elements['retention-days'].value)
      })
    });
    await loadAnalysisHistory();
    const removed = Number(result.removed_analyses || 0);
    elements['privacy-settings-status'].textContent = removed
      ? `Срок сохранён. Удалено старых анализов: ${formatNumber(removed)}.`
      : 'Срок хранения сохранён.';
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
  }
});
elements['delete-all-analyses'].addEventListener('click', async () => {
  if (!window.confirm('Безвозвратно удалить всю сохранённую историю анализов этого аккаунта?')) {
    return;
  }
  const button = elements['delete-all-analyses'];
  button.disabled = true;
  elements['privacy-settings-status'].textContent = '';
  try {
    const result = await requestJson('/api/privacy/analyses', {
      method: 'DELETE'
    });
    if (!elements['results-section'].classList.contains('hidden')) {
      state.jobId = null;
      state.stats = null;
      state.extremismTargetSummary = null;
      state.analysisName = '';
      state.labels = [];
      state.labelSources = {};
      state.categoryThresholds = {};
      state.categoryThresholdMetadata = {};
      elements['results-section'].classList.add('hidden');
      elements['messages-body'].replaceChildren();
      elements['result-caption'].textContent = '';
      elements['category-chart'].replaceChildren();
      elements['toxic-share-chart'].replaceChildren();
      elements['file-input'].value = '';
      elements['folder-input'].value = '';
      elements['selected-file'].textContent = '';
      elements['drop-zone'].classList.remove('has-file');
      state.file = null;
      state.files = [];
      elements['analyze-button'].disabled = true;
      setNavigationAvailability('results-section', false);
    }
    await loadAnalysisHistory();
    elements['privacy-settings-status'].textContent =
      `Удалено анализов: ${formatNumber(result.removed_analyses)}.`;
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
  }
});
elements['history-list'].addEventListener('click', async event => {
  const openButton = event.target.closest('.history-open[data-analysis-id]');
  const deleteButton = event.target.closest('.history-delete[data-analysis-id]');
  if (openButton) {
    if (state.pollTimer) window.clearTimeout(state.pollTimer);
    state.jobId = openButton.dataset.analysisId;
    state.page = 1;
    state.query = '';
    state.category = '';
    state.targetClass = '';
    state.sender = '';
    state.dateFrom = '';
    state.dateTo = '';
    state.minConfidence = 0;
    elements['search-input'].value = '';
    elements['sender-filter'].value = '';
    elements['date-from-filter'].value = '';
    elements['date-to-filter'].value = '';
    elements['confidence-filter'].value = '0';
    elements['confidence-value'].textContent = '0%';
    pollJob();
    return;
  }
  if (!deleteButton) return;
  const row = deleteButton.closest('.history-row');
  const filename = row.querySelector('.history-meta strong').textContent;
  if (!window.confirm(`Удалить сохранённый анализ «${filename}»?`)) return;
  deleteButton.disabled = true;
  try {
    await requestJson(
      `/api/analyses/${encodeURIComponent(deleteButton.dataset.analysisId)}`,
      {method: 'DELETE'}
    );
    if (state.jobId === deleteButton.dataset.analysisId) {
      state.jobId = null;
      state.stats = null;
      state.extremismTargetSummary = null;
      state.labels = [];
      state.labelSources = {};
      state.categoryThresholds = {};
      state.categoryThresholdMetadata = {};
      elements['results-section'].classList.add('hidden');
      setNavigationAvailability('results-section', false);
    }
    await loadAnalysisHistory();
    showToast('Сохранённый анализ удалён.');
  } catch (error) {
    deleteButton.disabled = false;
    showToast(error.message);
  }
});

function handleFilterChange(scroll = false) {
  state.page = 1;
  loadMessages().catch(error => showToast(error.message));
  if (scroll) window.setTimeout(scrollToMessages, 220);
}

elements['search-input'].addEventListener('input', () => {
  state.query = elements['search-input'].value;
  state.page = 1;
  updateActiveFilterBar();
  window.clearTimeout(loadMessages.timer);
  loadMessages.timer = window.setTimeout(() => {
    loadMessages().catch(error => showToast(error.message));
  }, 250);
});
elements['category-filter'].addEventListener('change', () => {
  state.category = elements['category-filter'].value;
  state.selectedCategories = state.category
    ? state.category.split(',')
    : [];
  updateDestructiveChartAccessibility();
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  handleFilterChange(true);
});
elements['target-candidate-filter'].addEventListener('click', () => {
  state.targetClass = state.targetClass
    === 'extremist_related_candidate'
    ? ''
    : 'extremist_related_candidate';
  elements['target-result-filter'].value = state.targetClass;
  elements['target-candidate-filter'].setAttribute(
    'aria-pressed',
    String(state.targetClass === 'extremist_related_candidate')
  );
  renderCategories(state.stats?.class_distribution || {});
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  handleFilterChange(true);
});
elements['retry-target-analysis'].addEventListener('click', async () => {
  if (!state.jobId) return;
  const button = elements['retry-target-analysis'];
  button.disabled = true;
  button.textContent = 'Пересчитываем…';
  try {
    await requestJson(
      `/api/analyses/${encodeURIComponent(state.jobId)}/target-classification`,
      {method: 'POST'}
    );
    await pollJob();
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = 'Повторить целевой анализ';
  }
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
  state.selectedCategories = [];
  state.targetClass = '';
  state.sender = '';
  state.dateFrom = '';
  state.dateTo = '';
  state.minConfidence = 0;
  state.sort = 'original';
  updateDestructiveChartAccessibility();
  elements['search-input'].value = '';
  elements['category-filter'].value = '';
  elements['target-result-filter'].value = '';
  elements['target-candidate-filter'].setAttribute('aria-pressed', 'false');
  renderCategories(state.stats?.class_distribution || {});
  elements['sender-filter'].value = '';
  elements['date-from-filter'].value = '';
  elements['date-to-filter'].value = '';
  elements['confidence-filter'].value = '0';
  elements['confidence-value'].textContent = '0%';
  elements['message-sort'].value = 'original';
  handleFilterChange();
  renderQuickCategoryFilters(state.stats?.class_distribution || {});
  updateActiveFilterBar();
});

elements['clear-active-filters'].addEventListener('click', () => {
  elements['reset-filters'].click();
  window.setTimeout(scrollToMessages, 220);
});
elements['empty-results-reset'].addEventListener('click', () => {
  elements['reset-filters'].click();
});
elements['active-filter-chips'].addEventListener('click', event => {
  const chip = event.target.closest('.active-filter-chip[data-filter]');
  if (!chip) return;
  switch (chip.dataset.filter) {
    case 'category':
      if (state.category === DESTRUCTIVE_FILTER) {
        state.category = '';
        state.selectedCategories = [];
      } else {
        state.selectedCategories = state.selectedCategories.filter(
          category => category !== chip.dataset.value
        );
        state.category = state.selectedCategories.join(',');
      }
      elements['category-filter'].value =
        state.selectedCategories.length === 1
          ? state.selectedCategories[0]
          : '';
      updateDestructiveChartAccessibility();
      renderCategories(state.stats?.class_distribution || {});
      renderQuickCategoryFilters(state.stats?.class_distribution || {});
      break;
    case 'target':
      state.targetClass = '';
      elements['target-result-filter'].value = '';
      elements['target-candidate-filter'].setAttribute(
        'aria-pressed',
        'false'
      );
      renderCategories(state.stats?.class_distribution || {});
      renderQuickCategoryFilters(state.stats?.class_distribution || {});
      break;
    case 'sender':
      state.sender = '';
      elements['sender-filter'].value = '';
      break;
    case 'date-from':
      state.dateFrom = '';
      elements['date-from-filter'].value = '';
      break;
    case 'date-to':
      state.dateTo = '';
      elements['date-to-filter'].value = '';
      break;
    case 'query':
      state.query = '';
      elements['search-input'].value = '';
      break;
    case 'confidence':
      state.minConfidence = 0;
      elements['confidence-filter'].value = '0';
      elements['confidence-value'].textContent = '0%';
      break;
    case 'sort':
      state.sort = 'original';
      elements['message-sort'].value = 'original';
      break;
    default:
      return;
  }
  handleFilterChange();
});

elements['message-sort'].addEventListener('change', () => {
  state.sort = elements['message-sort'].value;
  state.page = 1;
  loadMessages().catch(error => showToast(error.message));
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
elements['load-more-messages'].addEventListener('click', () => {
  loadNextMessages(true).catch(error => showToast(error.message));
});

if ('IntersectionObserver' in window) {
  const messageLoadObserver = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) {
      loadNextMessages().catch(error => showToast(error.message));
    }
  }, {rootMargin: '160px 0px'});
  messageLoadObserver.observe(elements['load-more-messages']);
}

for (const [button, format] of [
  [elements['export-csv'], 'csv'],
  [elements['export-json'], 'json']
]) {
  button.addEventListener('click', () => {
    if (!state.jobId) return;
    const params = new URLSearchParams({
      format,
      query: state.query,
      category: state.category === DESTRUCTIVE_FILTER ? '' : state.category,
      target_class: state.targetClass,
      destructive_only: String(state.category === DESTRUCTIVE_FILTER),
      sender: state.sender,
      min_confidence: state.minConfidence,
      sort: state.sort
    });
    if (state.dateFrom) params.set('date_from', state.dateFrom);
    if (state.dateTo) params.set('date_to', state.dateTo);
    window.location.href =
      `/api/analyses/${state.jobId}/export?${params.toString()}`;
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
  if (state.trainingTimer) window.clearInterval(state.trainingTimer);
  state.trainingTimer = null;
  state.file = null;
  state.files = [];
  state.jobId = null;
  state.page = 1;
  state.query = '';
  state.category = '';
  state.targetClass = '';
  state.sender = '';
  state.dateFrom = '';
  state.dateTo = '';
  state.minConfidence = 0;
  state.labels = [];
  state.labelSources = {};
  state.categoryThresholds = {};
  state.categoryThresholdMetadata = {};
  state.stats = null;
  state.extremismTargetSummary = null;
  elements['file-input'].value = '';
  elements['folder-input'].value = '';
  elements['selected-file'].textContent = '';
  elements['drop-zone'].classList.remove('has-file');
  elements['analyze-button'].disabled = true;
  elements['results-section'].classList.add('hidden');
  elements['messages-body'].replaceChildren();
  elements['result-caption'].textContent = '';
  elements['category-chart'].replaceChildren();
  elements['toxic-share-chart'].replaceChildren();
  elements['destructive-percentage'].textContent = '—%';
  elements['destructive-count'].textContent = '—';
  elements['destructive-found-share'].textContent = '—%';
  elements['destructive-clear-count'].textContent = '—';
  elements['destructive-clear-share'].textContent = '—%';
  updateDestructiveChartAccessibility();
  elements['admin-users-section'].classList.add('hidden');
  elements['admin-users-list'].replaceChildren();
  elements['history-list'].replaceChildren();
  elements['manual-text-input'].value = '';
  elements['manual-text-status'].textContent = '';
  elements['telegram-public-source-list'].replaceChildren();
  elements['telegram-source-status'].textContent = '';
  elements['telegram-status'].textContent =
    'Telegram Bot API: проверка настройки…';
  delete elements['telegram-status'].dataset.status;
  state.historyPage = 1;
  state.historyTotalPages = 1;
  elements['manage-users-button'].classList.add('hidden');
  elements['account-avatar'].textContent = '?';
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
  elements['account-avatar'].textContent = user.username.slice(0, 1).toUpperCase();
  elements['manage-users-button'].classList.toggle(
    'hidden', user.role !== 'admin'
  );
  elements['auth-screen'].classList.add('hidden');
  elements['app-shell'].classList.remove('hidden');
  activateViewFromLocation();
  try {
    const health = await requestJson('/api/health');
    elements['model-name'].textContent = health.model;
    elements['model-section-name'].textContent = health.model;
    await loadAnalysisHistory();
  } catch (error) {
    elements['model-name'].textContent = 'API недоступен';
    elements['model-section-name'].textContent = 'API недоступен';
    showToast(error.message);
    return;
  }
  try {
    await loadTelegramStatus();
  } catch (error) {
    elements['telegram-status'].textContent =
      `Не удалось получить состояние Telegram: ${error.message}`;
  }
  try {
    await loadTelegramPublicSources();
  } catch (error) {
    elements['telegram-source-status'].textContent =
      `Не удалось загрузить список каналов: ${error.message}`;
  }
  try {
    await loadPrivacySettings();
  } catch (error) {
    showToast(error.message);
  }
  try {
    await loadTrainingStatus();
  } catch (error) {
    elements['training-progress'].classList.remove('hidden');
    elements['training-status-title'].textContent =
      `Не удалось получить состояние обучения: ${error.message}`;
  }
  if (state.trainingTimer) window.clearInterval(state.trainingTimer);
  state.trainingTimer = window.setInterval(() => {
    loadTrainingStatus().catch(error => {
      elements['training-progress'].classList.remove('hidden');
      elements['training-status-title'].textContent =
        `Не удалось получить состояние обучения: ${error.message}`;
    });
  }, 10000);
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

window.submitToxiScopeAuth = async function (event) {
  if (event) event.preventDefault();
  const username = document.getElementById('auth-username');
  const password = document.getElementById('auth-password');
  const message = document.getElementById('auth-message');
  const submit = document.getElementById('auth-submit');
  const register = document.getElementById('register-mode');
  if (!username || !password || !message || !submit) return;
  submit.disabled = true;
  message.textContent = '';
  const endpoint = register?.getAttribute('aria-pressed') === 'true'
    ? 'register' : 'login';
  try {
    const response = await fetch('/api/auth/' + endpoint, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({username: username.value, password: password.value})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || 'Ошибка сервера');
    window.location.reload();
  } catch (error) {
    message.textContent = error.message;
  } finally {
    submit.disabled = false;
  }
};
