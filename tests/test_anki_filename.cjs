const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const source = html.slice(html.indexOf('function ankiFilename('), html.indexOf('async function exportAnki('));
const filename = vm.runInNewContext(source + '\nankiFilename');

test('prefer the UTF-8 title and keep exactly one deck extension', () => {
  const header = 'attachment; filename="deck.apkg"; filename*=UTF-8\'\'';
  assert.equal(filename(header + encodeURIComponent('Мой курс.apkg')), 'Мой курс.apkg');
  assert.equal(filename(header + 'My%20Deck.APKG.apkg'), 'My Deck.apkg');
  assert.equal(filename("attachment; filename*=utf-8'en'New%20Deck"), 'New Deck.apkg');
});

test('fall back when the extended parameter is invalid or unsafe', () => {
  for (const value of ['%', '%FF', '..%2Fdeck', 'a%5Cb', '%00', 'CON.apkg', '.apkg']) {
    assert.equal(filename('attachment; filename="safe.apkg"; filename*=UTF-8\'\'' + value), 'safe.apkg');
  }
});

test('use a default for missing or unsafe names', () => {
  for (const header of [null, '', 'attachment; filename="../deck"', 'attachment; filename=".."']) {
    assert.equal(filename(header), 'podmemory.apkg');
  }
});
