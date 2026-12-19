const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

// Runs the real page script from the consent helpers through renderResults() against a
// small fake DOM and a mocked /api/analyze-stream. Synthetic data only, no network.
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const start = html.indexOf("const keylessModel = 'vireonix:auto';");
const end = html.indexOf('function tsToSec');
const source = html.slice(start, end);

const PASTED = 'The garden pump moves 40 litres per minute.';
const RESULT = {
  title: 'Garden pump', tldr: 'The pump moves 40 litres per minute.', key_insights: ['Flow is 40 l/min'],
  flashcards: [{ q: 'How much does the pump move?', a: '40 litres per minute' }],
};

function element(id) {
  return {
    id, value: '', checked: false, hidden: false, disabled: false, textContent: '', innerHTML: '', onclick: null,
    style: {}, dataset: {}, classList: { add() {}, remove() {}, toggle() {} },
    addEventListener() {}, focus() { this.focused = true; }, scrollIntoView() {},
    querySelectorAll: () => [], querySelector: () => null, appendChild() {},
  };
}

function page({ input, model = 'llm7:gpt-oss:20b', consent = true }) {
  const nodes = {};
  const get = id => (nodes[id] ||= element(id));
  const requests = [];
  const toasts = [];
  const sse = `data: ${JSON.stringify({ stage: 'done', progress: 100, message: 'Done', data: RESULT })}\n`;
  const ctx = vm.createContext({
    TextDecoder, TextEncoder, JSON, Math, Date, Error, Promise, setTimeout: () => 0,
    localStorage: { getItem: () => null, setItem() {} },
    document: {
      getElementById: get, addEventListener() {}, querySelectorAll: () => [], querySelector: () => null,
      createElement: () => { const d = { set textContent(v) { this.innerHTML = String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }, innerHTML: '' }; return d; },
    },
    window: { addEventListener() {} },
    t: key => key, toast: (msg, kind) => toasts.push([kind, msg]),
    async fetch(url, init) {
      requests.push({ url, body: JSON.parse(init.body) });
      const bytes = new TextEncoder().encode(sse);
      let sent = false;
      const read = async () => {
        if (sent) return { done: true };
        sent = true;
        return { done: false, value: bytes };
      };
      return { ok: true, body: { getReader: () => ({ read }) } };
    },
  });
  get('modelSelect').value = model;
  vm.runInContext(source + '\nthis.analyze = analyze;', ctx);
  get('urlInput').value = input;
  get('llm7Consent').checked = consent;
  return { ctx, nodes, requests, toasts, click: () => ctx.analyze() };
}

test('pasted text with explicit LLM7 consent shows a summary and a usable question/answer card', async () => {
  const p = page({ input: PASTED });
  await p.click();
  assert.equal(p.requests.length, 1);
  assert.deepEqual(p.requests[0], {
    url: '/api/analyze-stream',
    body: { url: '', text: PASTED, model: 'llm7:gpt-oss:20b', llm7_consent: true, source_type: '' },
  });
  const shown = p.nodes.results.innerHTML;
  assert.match(shown, /The pump moves 40 litres per minute\./);
  assert.match(shown, /<div class="fc-q">How much does the pump move\?<\/div><div class="fc-a">40 litres per minute<\/div>/);
  assert.deepEqual(p.toasts, [['success', 'analysisComplete']]);
  assert.equal(p.nodes.llm7Consent.checked, false, 'consent is used once');
});

test('pasted text without consent sends nothing', async () => {
  const p = page({ input: PASTED, consent: false });
  await p.click();
  assert.equal(p.requests.length, 0);
  assert.deepEqual(p.toasts, [['error', 'confirmLLM7']]);
});

for (const link of ['https://example.invalid/talk', 'www.example.invalid/a', 'example.invalid/talk']) {
  test(`a link (${link}) is never sent to LLM7`, async () => {
    const p = page({ input: link });
    await p.click();
    assert.equal(p.requests.length, 0);
    assert.deepEqual(p.toasts, [['error', 'llm7NoUrl']]);
    assert.equal(p.nodes.llm7Consent.checked, true, 'a refused link does not use up consent');
  });
}

test('other models still send a link as url, not as text', async () => {
  const p = page({ input: 'https://example.invalid/talk', model: 'free/model' });
  await p.click();
  assert.equal(p.requests[0].body.url, 'https://example.invalid/talk');
  assert.equal(p.requests[0].body.text, '');
});
