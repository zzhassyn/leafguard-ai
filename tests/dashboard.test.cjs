const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../app/static/index.html'), 'utf8');
const i18n = fs.readFileSync(path.join(__dirname, '../app/static/i18n.js'), 'utf8');

class Element {
  constructor(tagName = 'DIV', className = '') {
    this.tagName = tagName.toUpperCase();
    this.className = className;
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.style = {};
    this.listeners = {};
    this.value = '';
    this.textContent = '';
    this.classList = {
      contains: token => this.className.split(/\s+/).includes(token),
      toggle: (token, force) => {
        const enabled = force ?? !this.classList.contains(token);
        const tokens = new Set(this.className.split(/\s+/).filter(Boolean));
        enabled ? tokens.add(token) : tokens.delete(token);
        this.className = [...tokens].join(' ');
        return enabled;
      },
      add: token => this.classList.toggle(token, true),
      remove: token => this.classList.toggle(token, false),
    };
  }
  set innerHTML(value) { this.markup = value; this.children = []; }
  get innerHTML() { return this.markup || ''; }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(name, listener) { this.listeners[name] = listener; }
  closest() { return this.editable ? this : null; }
  querySelector(selector) { return this.children.find(child => child.classList.contains(selector.slice(1))) || null; }
  focus() { this.focused = true; }
  scrollIntoView() { this.scrolled = true; }
}

function asset(assetId) {
  return {
    asset_id: assetId, rank: assetId === 'asset_a' ? 1 : 2, severity: 'critical',
    risk_7d: 0.7, risk_7d_pct: 70, workshop: 'A', fault_name_ru: 'Износ', fault_name_kk: 'Тозу',
  };
}

function detail(assetId, date = '2025-02-04') {
  return {
    fact: { ...asset(assetId), date, top_deviations: [], shap_factors: [] },
    explanation: { checklist_ru: [], checklist_kk: [] },
    history: {
      dates: ['2025-01-01', '2025-01-05', '2025-02-01', date, '2025-02-06'],
      risk_pct: [0, null, 50, 70, 99], repair_dates: [],
      sensors: { temperature: { name_ru: 'Температура', unit: '°C', actual: [1, 2], expected: [1, 1] } },
    },
  };
}

function overview(date = '2025-02-04') {
  return {
    date, kpis: { critical_count: 3, elevated_count: 2, total_monitored: 16 },
    risk_thresholds: { critical: 0.7, elevated: 0.4 },
    top_assets: [asset('asset_a'), asset('asset_b')],
    workshop_summary: [
      { workshop: 'A', critical_count: 2, elevated_count: 1, total_monitored: 12 },
      { workshop: 'B', critical_count: 1, elevated_count: 1, total_monitored: 4 },
    ],
  };
}

const response = value => ({ ok: true, json: async () => value });
const settle = () => new Promise(resolve => setImmediate(resolve));

async function dashboard(savedTheme, options = {}) {
  const elements = new Map();
  const nodes = [];
  for (const match of html.matchAll(/<(\w+)\b([^>]*)>/g)) {
    const attributes = Object.fromEntries([...match[2].matchAll(/([\w-]+)="([^"]*)"/g)].map(([, name, value]) => [name, value]));
    if (!attributes.id && !Object.keys(attributes).some(name => name.startsWith('data-'))) continue;
    const element = new Element(match[1], attributes.class || '');
    element.attributes = attributes;
    for (const [name, value] of Object.entries(attributes)) {
      if (name.startsWith('data-')) {
        element.dataset[name.slice(5).replace(/-([a-z])/g, (_, char) => char.toUpperCase())] = value;
      }
    }
    if (attributes.id) elements.set(attributes.id, element);
    nodes.push(element);
  }
  elements.get('workshopSelect').value = 'ALL';
  elements.get('typeSelect').value = 'ALL';
  const document = {
    documentElement: new Element('html', 'dark'),
    listeners: {},
    getElementById: id => { assert.ok(elements.has(id), `Missing HTML element: ${id}`); return elements.get(id); },
    createElement: tag => new Element(tag),
    querySelectorAll: selector => nodes.filter(node => selector.startsWith('.')
      ? node.classList.contains(selector.slice(1))
      : Object.hasOwn(node.attributes, selector.slice(1, -1))),
    addEventListener(name, listener) { this.listeners[name] = listener; },
  };
  const storage = new Map(savedTheme ? [['leafguard-theme', savedTheme]] : []);
  if (options.language) storage.set('leafguard-language', options.language);
  const plots = new Map();
  const requests = [];
  const context = vm.createContext({
    document, tailwind: {}, console,
    localStorage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value) },
    Plotly: { newPlot: (id, data, layout) => plots.set(id, { data, layout }), purge: id => plots.delete(id) },
    fetch: async url => {
      requests.push(url);
      if (url === '/api/health') return response({ status: options.metaFailure ? 'not_ready' : 'ready',
        ai_backend: { backend_name: 'deterministic_grounded', display_label: 'Deterministic SHAP Engine',
          numeric_guardrail: true, response_stats: { total: 0, returned_pass_rate: null } } });
      if (url === '/api/meta') return options.metaFailure ? { ok: false } : response({
        dates: ['2025-02-03', '2025-02-04', '2025-02-05'], default_date: '2025-02-04',
        workshops: ['A', 'B'], asset_types: ['pump'], asset_type_labels: { pump: ['Насос', 'Сорғы'] },
      });
      const parsed = new URL(url, 'http://localhost');
      if (parsed.pathname === '/api/overview') return response(overview(parsed.searchParams.get('date')));
      return response(detail(parsed.pathname.split('/').at(-1), parsed.searchParams.get('date')));
    },
  });
  for (const script of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)) {
    const source = script[1].includes('/static/i18n.js') ? i18n : script[2];
    if (source.trim()) vm.runInContext(source, context, { filename: 'index.html' });
  }
  await settle();
  const state = vm.runInContext('STATE', context);
  if (!options.metaFailure) assert.equal(elements.get('detailStatus').textContent, '', 'Dashboard initialization: ' + elements.get('detailStatus').textContent);
  function key(keyName, target = new Element(), extra = {}) {
    const event = { key: keyName, target, preventDefault() { this.prevented = true; }, ...extra };
    document.listeners.keydown(event);
    return event;
  }
  return { context, state, elements, document, storage, plots, requests, key };
}

test('theme toggle persists and updates Plotly colors; saved light theme restores at startup', async () => {
  const app = await dashboard('light');
  assert.equal(app.document.documentElement.classList.contains('dark'), false);
  assert.equal(app.elements.get('themeToggle').attributes['aria-label'], 'Тёмная тема');
  assert.equal(app.plots.get('sensorChart').layout.font.color, '#334155');
  app.elements.get('themeToggle').listeners.click();
  assert.equal(app.storage.get('leafguard-theme'), 'dark');
  assert.equal(app.plots.get('riskTrendChart').layout.font.color, '#cbd5e1');
  assert.equal(app.elements.get('themeToggle').attributes['aria-label'], 'Светлая тема');
  app.elements.get('themeToggle').listeners.click();
  assert.equal(app.storage.get('leafguard-theme'), 'light');
  assert.equal(app.elements.get('themeToggle').attributes['aria-label'], 'Тёмная тема');
  assert.equal(app.elements.get('themeToggle').textContent, '');
  app.context.localStorage.setItem = () => { throw new Error('Storage blocked'); };
  assert.doesNotThrow(() => app.context.setTheme('light'));
});

test('Kazakh startup and language changes translate filters without resetting their selections', async () => {
  const app = await dashboard('dark', { language: 'kk' });
  const { elements } = app;
  const choices = id => elements.get(id).children.map(option => option.textContent);
  assert.equal(app.document.documentElement.lang, 'kk');
  assert.equal(elements.get('dashboardTitle').textContent, 'Жабдықты бақылау');
  assert.equal(elements.get('themeToggle').attributes['aria-label'], 'Ашық тақырып');
  assert.equal(elements.get('typeLabel').textContent, 'Жабдық түрі');
  assert.deepEqual(choices('workshopSelect'), ['Барлық цехтар', 'Цех A', 'Цех B']);
  assert.deepEqual(choices('typeSelect'), ['Жабдықтың барлық түрі', 'Сорғы']);
  assert.match(elements.get('top10Container').children[0].innerHTML, /Тозу/);
  assert.equal(app.plots.get('riskTrendChart').data[0].name, 'Қауіп');
  assert.equal(elements.get('explRuBox').style.display, 'none');
  elements.get('workshopSelect').value = 'B';
  elements.get('typeSelect').value = 'pump';

  app.document.querySelectorAll('.lang-btn').find(button => button.dataset.lang === 'ru').listeners.click();

  assert.equal(app.storage.get('leafguard-language'), 'ru');
  assert.equal(app.document.documentElement.lang, 'ru');
  assert.deepEqual(choices('typeSelect'), ['Все типы оборудования', 'Насос']);
  assert.equal(elements.get('typeSelect').value, 'pump');
  assert.equal(elements.get('workshopSelect').value, 'B');
  assert.equal(app.state.selectedAsset, 'asset_a');
  assert.match(elements.get('top10Container').children[0].innerHTML, /Износ/);
  assert.equal(app.plots.get('riskTrendChart').data[0].name, 'Риск');
  assert.equal(elements.get('explKkBox').style.display, 'none');
});

test('a chat reply retains the language requested before switching the interface', async () => {
  const app = await dashboard(undefined, { language: 'kk' });
  let sent;
  let reply;
  app.context.fetch = (url, options) => new Promise(resolve => {
    sent = JSON.parse(options.body);
    reply = resolve;
  });
  const pending = app.context.sendChat('Нені тексеремін?');
  app.context.setLanguage('ru');
  reply(response({ answer: 'Дірілді тексеріңіз.', source: 'deterministic_grounded', grounding_verified: true }));
  await pending;
  assert.equal(sent.lang, 'kk');
  assert.match(app.elements.get('chatLog').innerHTML, /lang="kk"[^>]*>[\s\S]*Сандар тексерілді[\s\S]*Дірілді тексеріңіз/);
});

test('AI badge distinguishes verified responses from an unmeasured backend', async () => {
  const app = await dashboard();
  app.context.renderAiBackendStatus({ backend_name: 'soup_gguf:local.gguf',
    display_label: 'Local Soup Qwen2.5-3B RU/KZ (GGUF)', numeric_guardrail: true,
    response_stats: { total: 0, returned_pass_rate: null } });
  assert.match(app.elements.get('llmBadge').textContent, /ИИ: Локальная модель Soup/);
  assert.doesNotMatch(app.elements.get('llmBadge').textContent, /100%/);
  app.context.renderAiBackendStatus({ backend_name: 'soup_gguf:local.gguf',
    display_label: 'Local Soup Qwen2.5-3B RU/KZ (GGUF)', numeric_guardrail: true,
    response_stats: { total: 20, returned_pass_rate: 1 } });
  assert.match(app.elements.get('llmBadge').textContent, /Числа сверены в 100% ответов/);
  app.context.renderAiBackendStatus({ backend_name: 'deterministic_grounded',
    display_label: 'Deterministic SHAP Engine', numeric_guardrail: true,
    response_stats: { total: 0, returned_pass_rate: null } });
  assert.match(app.elements.get('llmBadge').textContent, /ИИ: Объяснение на основе расчётов/);
  assert.doesNotMatch(app.elements.get('llmBadge').textContent, /undefined|100%/);
});

test('backend badge remains useful when ML artifacts are unavailable', async () => {
  const app = await dashboard(undefined, { metaFailure: true });
  assert.match(app.elements.get('llmBadge').textContent, /ИИ: Объяснение на основе расчётов/);
  assert.doesNotMatch(app.elements.get('llmBadge').textContent, /checking|100%/);
  assert.match(app.elements.get('detailStatus').textContent, /Данные.*недоступны/);
});

test('workshop tiles summarize full counts and synchronize the filter', async () => {
  const app = await dashboard();
  const tiles = app.elements.get('workshopSummary').children;
  assert.equal(tiles.length, 3);
  assert.match(tiles[0].attributes['aria-label'], /всего 16/);
  tiles[2].onclick();
  await settle();
  assert.equal(app.elements.get('workshopSelect').value, 'B');
  assert.ok(app.requests.some(url => url.includes('workshop=B')));
  assert.equal(app.elements.get('workshopSummary').children[2].attributes['aria-pressed'], 'true');
});

test('arrows move dates and ranked assets, clamp at boundaries, and focus the active row', async () => {
  const app = await dashboard();
  app.key('ArrowLeft');
  await settle();
  assert.equal(app.state.selectedDate, '2025-02-03');
  assert.equal(app.elements.get('prevDayBtn').disabled, true);
  app.key('ArrowLeft');
  assert.equal(app.state.selectedDate, '2025-02-03');
  app.key('ArrowRight');
  await settle();
  assert.equal(app.state.selectedDate, '2025-02-04');
  app.key('ArrowDown');
  await settle();
  assert.equal(app.state.selectedAsset, 'asset_b');
  assert.equal(app.elements.get('top10Container').children[1].focused, true);
  app.key('ArrowDown');
  assert.equal(app.state.selectedAsset, 'asset_b');
  app.key('ArrowUp');
  await settle();
  assert.equal(app.state.selectedAsset, 'asset_a');
});

test('shortcuts leave editing, native selects, modifiers, and open modals alone', async () => {
  const app = await dashboard();
  for (const tag of ['input', 'textarea', 'select', 'div']) {
    const target = new Element(tag);
    target.editable = true;
    assert.equal(app.key('ArrowLeft', target).prevented, undefined);
  }
  assert.equal(app.key('ArrowDown', new Element(), { ctrlKey: true }).prevented, undefined);
  for (const id of ['uploadModal', 'metricsModal']) {
    app.elements.get(id).classList.remove('hidden');
    assert.equal(app.key('ArrowLeft').prevented, undefined);
    app.elements.get(id).classList.add('hidden');
  }
  assert.equal(app.state.selectedDate, '2025-02-04');
  assert.equal(app.state.selectedAsset, 'asset_a');
});

test('risk sparkline uses 35 calendar days, preserves zeros and gaps, and excludes future observations', async () => {
  const app = await dashboard();
  const { data, layout } = app.plots.get('riskTrendChart');
  assert.equal(data[0].x.length, 35);
  assert.equal(data[0].x[0], '2025-01-01');
  assert.equal(data[0].x[34], '2025-02-04');
  assert.equal(data[0].y[0], 0);
  assert.equal(data[0].y[1], null);
  assert.equal(data[0].y[34], 70);
  assert.equal(data[0].y.includes(99), false);
  assert.equal(data[0].connectgaps, false);
  assert.deepEqual(Array.from(layout.yaxis.range), [0, 100]);
  assert.equal(layout.shapes[0].y0, 40);
  assert.equal(layout.shapes[1].y0, 70);
  app.state.detail.history.risk_pct = [];
  app.context.renderRiskTrend();
  assert.ok(app.plots.get('riskTrendChart').data[0].y.every(value => value === null));
  assert.match(app.elements.get('riskTrendNote').textContent, /прогнозов нет/);
});

test('late asset and overview responses cannot overwrite the latest selection', async () => {
  const app = await dashboard();
  let pending = [];
  app.context.fetch = url => new Promise(resolve => pending.push({ url, resolve }));
  const first = app.context.selectAsset('asset_a');
  const second = app.context.selectAsset('asset_b');
  pending[1].resolve(response(detail('asset_b')));
  await second;
  pending[0].resolve(response(detail('asset_a')));
  await first;
  assert.equal(app.state.detail.fact.asset_id, 'asset_b');
  pending = [];
  app.key('ArrowLeft');
  app.key('ArrowRight');
  const latest = overview('2025-02-04');
  latest.top_assets = [];
  pending[1].resolve(response(latest));
  await settle();
  pending[0].resolve(response(overview('2025-02-03')));
  await settle();
  assert.equal(app.state.selectedDate, '2025-02-04');
  assert.equal(app.state.selectedAsset, null);
  assert.equal(app.state.detail, null);
  assert.equal(app.elements.get('detailPanel').classList.contains('hidden'), true);
});

test('chat replies are discarded when keyboard navigation changes the selected asset', async () => {
  const app = await dashboard();
  let resolveChat;
  const defaultFetch = app.context.fetch;
  app.context.fetch = (url, options) => url === '/api/chat'
    ? new Promise(resolve => { resolveChat = resolve; })
    : defaultFetch(url, options);
  const reply = app.context.sendChat('Question for A');
  app.key('ArrowDown');
  await settle();
  resolveChat(response({ answer: 'Advice for A', source: 'test' }));
  await reply;
  assert.equal(app.state.selectedAsset, 'asset_b');
  assert.equal(app.elements.get('chatLog').innerHTML, '');
});

test('engineer chat escapes generated HTML before rendering supported emphasis', async () => {
  const app = await dashboard();
  const defaultFetch = app.context.fetch;
  app.context.fetch = (url, options) => url === '/api/chat'
    ? Promise.resolve(response({ answer: '<img src=x onerror=alert(1)> **Advice**', source: '<script>bad</script>', grounding_verified: true }))
    : defaultFetch(url, options);
  await app.context.sendChat('What should I check?');
  const markup = app.elements.get('chatLog').innerHTML;
  assert.doesNotMatch(markup, /<img|<script>/);
  assert.match(markup, /&lt;img/);
  assert.match(markup, /<b>Advice<\/b>/);
});

test('slash focuses quick filter, filters ranking rows, and reset button restores full list', async () => {
  const app = await dashboard();
  const { elements } = app;
  assert.equal(elements.get('resetFiltersBtn').disabled, true);
  app.key('/');
  assert.equal(elements.get('assetSearchInput').focused, true);
  elements.get('assetSearchInput').value = 'asset_b';
  elements.get('assetSearchInput').listeners.input({ target: elements.get('assetSearchInput') });
  assert.equal(elements.get('top10Container').children.length, 1);
  assert.equal(elements.get('top10Container').children[0].dataset.assetId, 'asset_b');
  assert.equal(elements.get('resetFiltersBtn').disabled, false);
  elements.get('resetFiltersBtn').listeners.click();
  assert.equal(elements.get('top10Container').children.length, 2);
  assert.equal(elements.get('resetFiltersBtn').disabled, true);
});

test('interactive crew checklist toggles completion state and updates progress counter', async () => {
  const app = await dashboard();
  app.state.detail.explanation.checklist_ru = ['Проверить подшипник', 'Замерить ток'];
  app.context.renderDetail();
  assert.equal(app.elements.get('checklistProgress').textContent, '0/2');
  app.elements.get('checklistUl').children[0].onclick();
  assert.equal(app.elements.get('checklistProgress').textContent, '1/2');
  assert.equal(app.elements.get('checklistUl').children[0].classList.contains('is-done'), true);
});
