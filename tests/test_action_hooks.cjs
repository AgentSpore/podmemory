const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const section = (start, end) => html.slice(html.indexOf(start), html.indexOf(end));
const source = section('function requiredNode(', 'const LANGS =') +
  section('// Reads the re-analysis stream', 'function downloadMd(') +
  section('function viewAnalysis(', 'function deleteFromLibrary(');

function page() {
  const events = [];
  const nodes = {};
  const document = {
    dispatchEvent(e) { assert.equal(e.detail, undefined); events.push(e.type); },
    createElement() { return {click() { events.push('download'); }}; },
    getElementById(id) {
      return nodes[id] ??= { value: '', style: {}, classList: {add() {}, remove() {}}, focus() {}, scrollIntoView() {} };
    },
  };
  const ctx = vm.createContext({
    document, Event, TextDecoder, URL, HTMLButtonElement: class {},
    window: { matchMedia: () => ({matches:false}), setTimeout: () => 1 },
    clearTimeout, uploadedFile: null, fileTranscript: null, materialVersion: 0,
    currentAnalysis: null, library: [], cancelSpeech: null,
    analyzeFullBook() {}, analyzeSelectedChapters() {}, downloadMd() {}, startQuizFromResults() {},
    t: key => key, toast() {}, takeConsent: () => ({}), switchTab() {},
  });
  document.getElementById('modelSelect').value = 'synthetic';
  vm.runInContext(source, ctx);
  return {ctx, events, nodes};
}

test('count only fresh, nonempty Q/A, first answer and successful download', async () => {
  const {ctx, events, nodes} = page();
  const data = {title:'private', flashcards:[{q:'Question', a:'Answer'}]};
  ctx.fetch = async () => new Response('data: '+JSON.stringify({stage:'done', data})+'\n');
  await ctx.analyze();
  assert.deepEqual(events, []);
  await ctx.analyze('private');
  assert.deepEqual(events, ['pm:material','pm:cards']);
  const flip = nodes.results.innerHTML.match(/class="fc-preview"[^>]+onclick="([^"]+)"/)[1];
  ctx.button = {setAttribute() {}, classList:{toggle:()=>true}};
  for (let i=0; i<2; i++) vm.runInContext('(function(){'+flip+'}).call(button)',ctx);
  assert.deepEqual(events.splice(2), ['pm:reveal']);
  ctx.fetch = async () => new Response(null, {status:500});
  await ctx.exportAnki();
  ctx.fetch = async () => new Response('');
  await ctx.exportAnki();
  assert.deepEqual(events.splice(2), []);
  ctx.fetch = async () => new Response('PK synthetic deck');
  await ctx.exportAnki();
  assert.deepEqual(events.splice(2), ['download','pm:anki']);
  ctx.library.push({...data, id:'saved'});
  ctx.viewAnalysis('saved');
  vm.runInContext('(function(){'+flip+'}).call(button)',ctx);
  await ctx.exportAnki();
  assert.deepEqual(events.splice(2), ['download','pm:anki_saved']);
  data.flashcards[0].a = ' ';
  ctx.fetch = async () => new Response('data: '+JSON.stringify({stage:'done', data})+'\n');
  await ctx.analyze('private');
  assert.deepEqual(events.splice(2), ['pm:material']);
});

test('browser Whisper emits completion only for a usable transcript', async () => {
  const {ctx, events} = page();
  let text = ' ';
  ctx.Worker = class {
    postMessage() {
      queueMicrotask(() => this.onmessage({data:{type:'done', language:'ru', text}}));
    }
    terminate() {}
  };
  const audio = new Float32Array(10);
  await assert.rejects(ctx.recognizeSpeech(audio, 0), /speechFailed/);
  assert.deepEqual(events, ['pm:whisper_start']);
  text = 'private transcript';
  await ctx.recognizeSpeech(audio, 0);
  assert.deepEqual(events, ['pm:whisper_start','pm:whisper_start','pm:whisper_done']);
});

test('language uses the final parameter and persists manual selection across reload', () => {
  const button = {};
  const location = new URL('https://podmemory.agentspore.com/?lang=ru&src=test&lang=zh#pm-test');
  const storage = new Map();
  const context = {
    URL, URLSearchParams, location,
    history: {state: null, replaceState(_, __, url) { location.href = url.href; }},
    document: {documentElement: {}, querySelectorAll: () => [], querySelector: () => null},
    requiredNode: () => button, updateReviewHints() {},
    localStorage: {getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v)},
    navigator: {language: 'ru'}
  };
  const loadPage = () => vm.runInNewContext(section('const LANGS =', '// ─── State'), {...context});
  loadPage();
  assert.equal(button.textContent, 'CN');
  button.onclick();
  assert.deepEqual(location.searchParams.getAll('lang'), ['en']);
  assert.equal(location.searchParams.get('src'), 'test');
  assert.equal(location.hash, '#pm-test');
  loadPage();
  assert.equal(button.textContent, 'EN');
});

test('the public root keeps English metadata across browser and saved preferences', () => {
  const root = 'https://podmemory.agentspore.com/';
  for (const language of ['ru-RU', 'zh-CN', 'en-US']) {
    let canonical = root;
    const document = {
      documentElement: {lang: 'en'},
      querySelectorAll: () => [],
      querySelector: selector => selector === 'link[rel="canonical"]'
        ? {setAttribute(_, value) { canonical = value; }} : null
    };
    const context = {
      URLSearchParams, location: new URL(root + '?src=test'), document,
      requiredNode: () => ({}), navigator: {language},
      localStorage: {getItem: () => language === 'en-US' ? 'ru' : null}
    };
    vm.runInNewContext(section('const LANGS =', '// ─── State'), context);
    assert.equal(document.documentElement.lang, 'en');
    assert.equal(canonical, root);
  }
});
