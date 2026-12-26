const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const source = html.slice(html.indexOf("const keylessModel = 'vireonix:auto';"), html.indexOf('// ─── Load Config'));

function setup(model) {
  const nodes = {
    modelSelect: { value: model, listeners: {}, addEventListener(type, fn) { this.listeners[type] = fn; } },
    vireonixConsent: { checked: false, focus() {} },
    llm7Consent: { checked: false, focused: false, focus() { this.focused = true; } },
    vireonixNotice: { hidden: true },
    llm7Notice: { hidden: true },
  };
  const toasts = [];
  const ctx = vm.createContext({
    document: { getElementById: id => nodes[id], addEventListener() {} },
    window: { addEventListener() {} },
    t: key => key,
    toast: (msg) => toasts.push(msg),
  });
  vm.runInContext(source + '\nthis.takeConsent = takeConsent; this.resetSharing = resetSharing;', ctx);
  return { ctx, nodes, toasts };
}

test('choosing an LLM7 model shows the provider notice and policy', () => {
  const { ctx, nodes } = setup('llm7:gpt-oss:20b');
  ctx.resetSharing();
  assert.equal(nodes.llm7Notice.hidden, false);
  assert.equal(nodes.vireonixNotice.hidden, true);
  assert.match(html, /<div id="llm7Notice" hidden>[\s\S]*?href="https:\/\/llm7\.io\/privacy"/);
  nodes.modelSelect.value = 'free/model';
  ctx.resetSharing();
  assert.equal(nodes.llm7Notice.hidden, true);
});

test('LLM7 needs the checkbox for every analysis', () => {
  const { ctx, nodes, toasts } = setup('llm7:gpt-oss:20b');
  assert.equal(ctx.takeConsent('llm7:gpt-oss:20b'), null);
  assert.deepEqual(toasts, ['confirmLLM7']);
  assert.ok(nodes.llm7Consent.focused);
  nodes.llm7Consent.checked = true;
  assert.deepEqual({ ...ctx.takeConsent('llm7:gpt-oss:20b') }, { llm7_consent: true });
  assert.equal(nodes.llm7Consent.checked, false);
  assert.equal(ctx.takeConsent('llm7:gpt-oss:20b'), null);
});

test('changing the model clears a given LLM7 consent', () => {
  const { ctx, nodes } = setup('llm7:gpt-oss:20b');
  nodes.llm7Consent.checked = true;
  nodes.modelSelect.listeners.change();
  assert.equal(nodes.llm7Consent.checked, false);
});

test('other models send no LLM7 consent', () => {
  const { ctx, nodes } = setup('free/model');
  nodes.llm7Consent.checked = true;
  assert.deepEqual({ ...ctx.takeConsent('free/model') }, {});
});

