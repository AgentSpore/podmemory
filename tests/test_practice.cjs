const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'src/podmemory/static/index.html'), 'utf8');
test('study assets are served and included in production', () => {
  const rules = fs.readFileSync(path.join(root, '.dockerignore'), 'utf8').split('\n');
  for (const name of ['practice.js','gift.js']) {
    assert.ok(html.includes('src="/static/' + name + '"'));
    assert.ok(rules.includes('!src/podmemory/static/' + name));
    assert.ok(fs.statSync(path.join(root, 'src/podmemory/static', name)).size);
  }
  assert.ok(html.indexOf('src="/static/gift.js"') < html.indexOf('src="/static/practice.js"'));
});
