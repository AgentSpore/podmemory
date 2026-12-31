const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const pageHelpers = html.slice(html.indexOf('function requiredNode('), html.indexOf('const LANGS ='));
const source = pageHelpers + html.slice(html.indexOf("const keylessModel ="), html.indexOf('// ─── Load Config'));

test('public analysis consent is one-shot and separate from Vireonix', () => {
  class Element {addEventListener() {} focus() {}}
  class Input extends Element {}
  class Select extends Element {}
  const nodes = {modelSelect:new Select(),publicAiConsent:new Input(),vireonixConsent:new Input(),vireonixNotice:{},publicAiNotice:{}};
  const ctx=vm.createContext({HTMLInputElement:Input, HTMLSelectElement:Select, window:new Element(),
    document:{getElementById:id=>nodes[id],addEventListener(){}},toast(){},t:x=>x});
  vm.runInContext(source,ctx);
  const model='apiaifree:free-ai';
  nodes.modelSelect.value=model;
  ctx.resetSharing();
  assert.equal(nodes.publicAiNotice.hidden,false);
  assert.equal(nodes.vireonixNotice.hidden,true);
  nodes.vireonixConsent.checked=true;
  assert.equal(ctx.takeConsent(model),null);
  nodes.publicAiConsent.checked=true;
  assert.equal(JSON.stringify(ctx.takeConsent(model)), '{"apiaifree_consent":true}');
  assert.equal(ctx.takeConsent(model),null);
  nodes.publicAiConsent.checked=true;
  ctx.resetSharing();
  assert.equal(ctx.takeConsent(model),null);
});

test('language lookup works in older WebViews and ignores invalid stored languages', () => {
  const block = html.slice(html.indexOf('const LANGS ='), html.indexOf('function applyLang('));
  for (const [language, expected] of [['ru','Конспект'], ['zh','摘要'], ['en','Analysis'], ['constructor','Analysis']]) {
    const context = vm.createContext({localStorage:{getItem:()=>language}});
    vm.runInContext('Object.hasOwn = undefined;\n' + block, context);
    assert.equal(context.t('analysis'), expected);
  }
});
