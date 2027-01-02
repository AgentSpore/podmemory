const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const gift = require('../src/podmemory/static/gift.js');

test('exports independent RU and EN essay questions with ungraded model answers', () => {
  const pair = Object.freeze({ q: ' Что взять? ', a: 'Тарелку 🍽️' });
  const result = gift.serialize(Object.freeze([pair, { q: 'Why?', a: 'Last in, first out.' }]));
  assert.equal(result, '::PodMemory 1::[html]Что взять? {####[html]Тарелку 🍽️}\n\n' +
    '::PodMemory 2::[html]Why? {####[html]Last in, first out.}\n');
});

test('literal formatting survives without introducing extra questions, tags or fields', () => {
  const result = gift.serialize([{
    q: '::Q::\r\n\n// <img> & &&035;\\n',
    a: '[plain]{=x~y}####:\r$CATEGORY: A',
  }]);
  assert.equal(result, String.raw`::PodMemory 1::[html]\:\:Q\:\:<br><br>// &lt;img&gt; &amp; &amp;&amp;035;\\n {####[html][plain]\{\=x\~y\}\#\#\#\#\:<br>$CATEGORY\: A}` + '\n');
});

test('preserves explicit choice keys and feedback, blocks injected answer weights', () => {
  const card = {q:'First?', a:'A', options:['%50%[html]B', 'A', 'C#='], correctIndex:1};
  assert.equal(gift.serialize([{...card, explanation:'A came first.'}]),
    '::PodMemory 1::[html]First? {\n~[html]%50%[html]B\n=[html]A\n~[html]C\\#\\=\n####[html]A came first.\n}\n');
  assert.match(gift.serialize([{...card,correctIndex:0}]), /\n=\[html\]%50%.*\n~\[html\]A\n/);
  assert.match(gift.serialize([card]), /####\[html\]A\n/);
});

test('rejects empty or malformed inputs before exporting any questions', () => {
  const valid = {q:'Q', a:'A'};
  const choice = {...valid, options:['A','B'], correctIndex:0};
  for (const card of [null, {}, 1, {...valid, a:'  '}, {...valid, q:'\0Q'}, {...valid, q:42},
    {...valid, correctIndex:1}, {...valid, options:['A','B']}, {...choice, correctIndex:-1},
    {...choice, correctIndex:2}, {...choice, correctIndex:0.5}, {...choice, options:['A',' A ']},
    {...choice, options:['A',' ']}, {...choice, options:['A']}, {...choice, explanation:42}]) {
    assert.equal(gift.validate(card), false);
    assert.throws(() => gift.serialize([valid,card]), TypeError);
  }
  assert.throws(() => gift.serialize([]), TypeError);
  assert.throws(() => gift.serialize(new Array(2)), TypeError);
});

test('browser API works with no network, storage or DOM', () => {
  const window = {};
  vm.runInNewContext(fs.readFileSync(require.resolve('../src/podmemory/static/gift.js'),'utf8'), {window});
  assert.equal(Reflect.get(window, 'PodGift').serialize([{q:'Q',a:'A'}]),
    '::PodMemory 1::[html]Q {####[html]A}\n');
});
