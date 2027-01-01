const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const pageHelpers = html.slice(html.indexOf('function requiredNode('), html.indexOf('const LANGS ='));
const start = html.indexOf('function sm2(');
const script = pageHelpers + html.slice(start, html.indexOf('</script>', start));

function session() {
  const elements = new Map();
  const events = {};
  const saved = [];
  const document = {
    body: {}, activeElement: { tagName: "BUTTON" },
    addEventListener(name, callback) { events[name] = callback; },
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, element());
      return elements.get(id);
    },
    querySelectorAll: selector => selector === '.rate-btn' ? [good] : [],
    querySelector: selector => selector === '.rate-btn[data-quality="3"]' ? good : null,
  };
  function element() {
    const classes = new Set();
    return {
      dataset: {}, style: {},
      classList: {
        add: name => classes.add(name), remove: name => classes.delete(name),
        toggle: (name, active) => active ? classes.add(name) : classes.delete(name),
        contains: name => classes.has(name),
      },
      focus() { document.activeElement = this; },
      click() { this.onclick(); },
    };
  }
  const good = element();
  good.dataset.quality = '3';
  const context = {
    document, quizSession: null, srData: {}, t: key => key,
    library: [{ id: 'one', title: 'Review', flashcards: [{ q: 'Q', a: 'A' }] }],
    localStorage: { setItem: (key, value) => saved.push([key, value]) },
    analyze: () => { context.submissions++; }, submissions: 0,
  };
  vm.runInNewContext(script, context);
  return { context, saved, get: document.getElementById, key: events.keydown };
}

test('the quiz owns focus, then one grade ends review even on repeated keydown', () => {
  const { context, saved, get, key } = session();
  get('screenQuiz').classList.add('active');
  context.initQuiz();
  assert.equal(context.document.activeElement, get('quizCard'));
  get('quizCard').click();
  assert.equal(get('quizA').textContent, 'A');
  key({ key: '3' });
  key({ key: '3' });
  assert.equal(saved.length, 1);
  assert.equal(saved[0][0], 'pm_sr');
  assert.equal(JSON.parse(saved[0][1])['one:0'].repetitions, 1);
  assert.equal(context.document.activeElement, get('quizBack'));
  assert.equal(get('quizRatings').classList.contains('visible'), false);
});

test('Enter in controls or during IME composition never sends material', () => {
  const { context, get, key } = session();
  get('screenAnalyze').classList.add('active');
  const enter = { key: 'Enter', target: get('urlInput'), preventDefault() {} };
  for (const id of ['fileInput', 'langToggle', 'themeToggle', 'modelSelect', 'vireonixConsent']) {
    key({ ...enter, target: get(id) });
  }
  key({ ...enter, isComposing: true });
  key({ ...enter, shiftKey: true });
  assert.equal(context.submissions, 0);
  key(enter);
  assert.equal(context.submissions, 1);
});

test('review stays with the selected deck and ignores modified keys', () => {
  const {context, get, key, saved} = session();
  context.library.push({id:'two',title:'Other',flashcards:[{q:'Other',a:'Other'}]});
  get('screenQuiz').classList.add('active');
  context.initQuiz('one');
  assert.equal(context.quizSession.total,1);
  get('quizCard').click();
  key({key:'3',ctrlKey:true});
  assert.equal(saved.length,0);
  key({key:'3'});
  assert.equal(get('quizBadge').textContent,'1');
  assert.ok(context.srData['one:0']);
});

test('failed write leaves the same card due, empty quiz clears stale ratings', () => {
  const {context,get,key} = session();
  context.toast = () => {};
  context.localStorage.setItem = () => { throw Error('QuotaExceededError'); };
  get('screenQuiz').classList.add('active');
  context.initQuiz();
  get('quizCard').click();
  key({key:'3'});
  assert.equal(context.getDueCards().length,1);
  context.library=[];
  context.initQuiz();
  key({key:'3'});
  assert.equal(context.quizSession,null);
  assert.equal(get('quizRatings').classList.contains('visible'),false);
});

test('a completed deck shows its own next review and a route to other due cards', () => {
  const {context,get} = session();
  context.library.push({id:'two',title:'Other',flashcards:[{q:'Other',a:'Other'}]});
  const next = Date.now()+86400000;
  context.srData['one:0'] = {nextReview:next};
  context.initQuiz('one');
  assert.equal(context.quizSession,null);
  assert.equal(get('quizEmptyTitle').textContent,'caughtUp');
  assert.ok(get('quizEmptyHint').textContent.startsWith('nextReview'));
  assert.equal(get('otherDecks').hidden,false);
  context.initQuiz();
  assert.equal(get('quizQ').textContent,'Other');
});
