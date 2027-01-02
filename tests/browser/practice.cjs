// Run against a local PodMemory server with Playwright available on NODE_PATH.
const assert = require('node:assert/strict');
const {chromium, firefox, webkit} = require('playwright');
const localOrigin = 'http://127.0.0.1:18652';
const cards = [
  {q:'Кто первый?', a:'А'},
  {q:'Which plate?', a:'C', options:['B','C'], correctIndex:1, explanation:'C went on last.'},
  {q:'', a:'skip'},
];

async function prepare(page, lang) {
  const events = [];
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== localOrigin) return route.abort();
    if (url.pathname === '/api/config') {
      return route.fulfill({json:{models:[{id:'offline', name:'Offline'}], default_model:'offline'}});
    }
    if (!url.pathname.startsWith('/api/')) return route.continue();
    events.push(url.pathname);
    if (url.pathname === '/api/transcribe') return route.fulfill({json:{text:'Draft transcript'}});
    if (url.pathname !== '/api/analyze-stream') return route.abort();
    const result = {stage:'done', data:{title:'Study', flashcards:cards}};
    return route.fulfill({contentType:'text/event-stream', body:'data: ' + JSON.stringify(result) + '\n\n'});
  });
  await page.goto(localOrigin + '/?lang=' + lang + '#pm-test');
  return events;
}

async function finish(page, press) {
  await press('#sampleStart');
  await press('dialog .primary');
  for (let n = 1; n <= 3; n++) {
    assert.equal(await page.locator('dialog h2').innerText(), n + ' / 3');
    assert.equal(await page.locator('dialog .answer').count(), 0);
    await press('dialog .primary');
    assert.ok(await page.locator('dialog .answer').innerText());
    if (n < 3) await press('dialog .primary');
  }
}

async function run(browser, lang, width) {
  const touch = width < 600;
  const page = await browser.newPage({viewport:{width, height:720}, hasTouch:touch});
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  const events = await prepare(page, lang);
  const press = s => touch ? page.locator(s).tap() : page.locator(s).press('Enter');
  await press('#pastePanel summary');
  await page.fill('#pasteInput', 'My notes · Конспект');
  const before = await page.evaluate(() => JSON.stringify(localStorage));
  await finish(page, press);
  await press('dialog .primary');
  assert.equal(await page.inputValue('#pasteInput'), 'My notes · Конспект');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'pasteInput');
  assert.equal(await page.evaluate(() => JSON.stringify(localStorage)), before);
  assert.deepEqual(events, []);
  await press('#analyzeBtn');
  await press('#giftStart');
  assert.equal(await page.locator('fieldset input').count(), 2);
  await page.locator('dialog > label input').uncheck();
  assert.ok(await page.locator('dialog .primary').isDisabled());
  await page.locator('fieldset input').last().check();
  const download = page.waitForEvent('download');
  await press('dialog .primary');
  const file = await download;
  assert.equal(file.suggestedFilename(), 'podmemory.gift.txt');
  const data = await require('node:fs/promises').readFile(await file.path(), 'utf8');
  assert.ok(data.includes('Which plate?') && !data.includes('Кто первый?'));
  assert.ok(data.includes('=[html]C') && data.includes('C went on last.'));
  assert.deepEqual(events, ['/api/analyze-stream']);
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkFile(browser) {
  const page = await browser.newPage();
  const events = await prepare(page, 'ru');
  await page.setInputFiles('#fileInput', {name:'note.mp3',mimeType:'audio/mpeg',buffer:Buffer.from('test')});
  await page.click('#analyzeBtn');
  await page.waitForSelector('#reviewBlock');
  await finish(page, s => page.locator(s).click());
  page.once('dialog', d => d.dismiss());
  await page.locator('dialog .primary').click();
  assert.equal(await page.locator('#fileInput').evaluate(el => el.files.length), 1);
  assert.ok(await page.isVisible('#reviewBlock'));
  page.once('dialog', d => d.accept());
  await page.locator('dialog .primary').click();
  assert.equal(await page.locator('#fileInput').evaluate(el => el.files.length), 0);
  assert.deepEqual(events, ['/api/transcribe']);
  assert.ok(!await page.isVisible('#reviewBlock'));
  assert.ok(await page.isEnabled('#analyzeBtn'));
  await page.close();
}

async function checkLegacy(browser) {
  const page = await browser.newPage();
  await page.addInitScript(() => { delete HTMLDialogElement.prototype.showModal; });
  await prepare(page, 'en');
  await page.evaluate(() => window.renderResults({title:'Legacy',flashcards:[{q:'Q',a:'A'}]}));
  assert.ok(!await page.isVisible('#sampleStart'));
  assert.ok(!await page.isVisible('#giftStart'));
  assert.ok(await page.isVisible('[onclick="exportAnki()"]'));
  await page.close();
}

(async () => {
  for (const engine of [chromium, webkit, firefox]) {
    const browser = await engine.launch();
    try {
      for (const lang of ['ru', 'en']) {
        for (const width of [360, 390, 1280]) await run(browser, lang, width);
      }
      await checkFile(browser);
      await checkLegacy(browser);
      console.log(engine.name(), 'OK');
    } finally { await browser.close(); }
  }
})();
