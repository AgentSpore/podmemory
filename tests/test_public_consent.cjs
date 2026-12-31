const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const source = html.slice(html.indexOf("const keylessModel ="), html.indexOf('// ─── Load Config'));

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
