const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const pageHelpers = html.slice(html.indexOf('function requiredNode('), html.indexOf('const LANGS ='));
const source = pageHelpers + html.slice(html.indexOf('function selectFile('), html.indexOf('function showChapterPicker('));

function setup() {
  const calls = [];
  const ctx = vm.createContext({
    uploadedFile: null, fileTranscript: null, materialVersion: 0,
    fileStatus: {style:{}}, fileStatusText: {}, document: {getElementById: () => ({style:{}})},
    resetSharing() { ctx.materialVersion++; },
    FormData: class {append(key, file) {this.file = file;}},
    async fetch(url, {body}) {
      calls.push(body.file.name);
      return {ok:true, json:async () => ({text:body.file.name})};
    },
    showTranscriptReview: async text => text,
    t: key => key, toast: () => {}, window: {}, calls
  });
  vm.runInContext(source,ctx);
  ctx.selectFile({name:'A',size:10});
  return ctx;
}

test('changing files during transcription cannot cache the previous result', async () => {
  const ctx = setup();
  const first = ctx.transcribeFile();
  ctx.selectFile({name:'B', size:20});
  await first.catch(() => null);
  assert.equal(await ctx.transcribeFile(), 'B');
});

test('retry uses only the approved edit', async () => {
  const ctx = setup();
  ctx.showTranscriptReview = async () => 'edited';
  assert.equal(await ctx.transcribeFile(), 'edited');
  ctx.showTranscriptReview = async text => text;
  assert.equal(await ctx.transcribeFile(), 'edited');
});

test('cancellation never caches unapproved content', async () => {
  const ctx = setup();
  ctx.showTranscriptReview = async () => { throw new Error('Cancelled'); };
  await assert.rejects(ctx.transcribeFile());
  assert.equal(ctx.fileTranscript, null);
});

function bookSetup() {
  const ctx = setup();
  ctx.publicModel = 'apiaifree:free-ai';
  const picker = {innerHTML: '', style: {}, querySelectorAll: () => ctx.boxes};
  const nodes = {chapterPicker:picker, fileStatus:ctx.fileStatus, modelSelect:{value:'vireonix:auto'},
    speechLanguage:{value:''}, pasteInput:{value:'old text'}, transcriptInput:{value:''}, urlInput:{value:''}, whisperProgress:{style:{}}};
  ctx.document.getElementById = id => nodes[id];
  ctx.document.querySelector = () => null;
  ctx.document.querySelectorAll = () => { throw new Error('Unscoped chapter selection'); };
  ctx.takeConsent = () => ({vireonix_consent:true});
  ctx.esc = String;
  ctx.renderResults = () => { ctx.rendered = true; };
  ctx.fetch = async (_, {body}) => {
    ctx.calls.push(JSON.parse(body).text);
    return {ok:true,json:async () => ({tldr:'done'})};
  };
  ctx.boxes = [0,1].map(idx => ({dataset:{idx},closest:()=>null}));
  vm.runInContext(html.slice(html.indexOf('function showChapterPicker('),
    html.indexOf('function showTranscriptReview(')), ctx);
  ctx.open = name => {
    ctx.selectFile({name,size:5});
    ctx.window._bookChapters = [1,2].map(i => ({title:name+i,text:name+i}));
    ctx.showChapterPicker(ctx.window._bookChapters);
  };
  return {ctx,picker,nodes};
}

test('only current book selections are submitted after replacing a file', async () => {
  const {ctx,picker,nodes} = bookSetup();
  ctx.open('A');
  assert.equal(nodes.pasteInput.value,'');
  ctx.open('B');
  ctx.showChapterPicker(ctx.window._bookChapters);
  assert.equal((picker.innerHTML.match(/chapter-cb/g)||[]).length,2);
  assert.ok(!picker.innerHTML.includes('A1'));
  ctx.boxes.shift();
  await ctx.analyzeSelectedChapters();
  assert.deepEqual(ctx.calls,['B2']);
});

test('changing file during final chapter prevents stale results', async () => {
  const {ctx} = bookSetup();
  ctx.open('A');
  ctx.boxes.pop();
  const pending = ctx.analyzeSelectedChapters();
  ctx.open('B');
  await pending;
  assert.ok(!ctx.rendered);
  assert.equal(ctx.window._bookChapters[0].title,'B1');
});

test('full book is passed only to the explicit action and never cached as hidden text', async () => {
  const {ctx,nodes} = bookSetup();
  ctx.open('A');
  ctx.analyze = text => ctx.calls.push(text);
  await ctx.analyzeFullBook();
  assert.deepEqual(ctx.calls,['A1\n\nA2']);
  assert.equal(nodes.transcriptInput.value,'');
});

test('failed chapters leave the selection ready for a new attempt', async () => {
  const {ctx} = bookSetup();
  ctx.open('A');
  const button = {textContent:'Analyze',disabled:false};
  ctx.document.querySelector = () => button;
  ctx.fetch = async () => ({ok:false,json:async () => ({detail:'Unavailable'})});
  await ctx.analyzeSelectedChapters();
  assert.equal(button.disabled,false);
  assert.equal(button.textContent,'Analyze');
  assert.ok(!ctx.rendered);
});

test('public chapter starts are spaced even for instant responses', async () => {
  const {ctx,nodes} = bookSetup();
  ctx.open('A');
  nodes.modelSelect.value = ctx.publicModel;
  ctx.takeConsent = () => ({apiaifree_consent:true});
  let now = 0;
  ctx.performance = {now:()=>now};
  ctx.setTimeout = (fn, delay) => { now += delay; fn(); };
  const starts = [];
  const send = ctx.fetch;
  ctx.fetch = (...args) => { starts.push(now); return send(...args); };
  await ctx.analyzeSelectedChapters();
  assert.equal(starts.length,2);
  assert.ok(starts[1]-starts[0] >= 1000);
  assert.deepEqual(ctx.calls,['A1','A2']);
  assert.ok(ctx.rendered);
});

test('partial chapter results never announce complete success', async () => {
  const {ctx} = bookSetup();
  ctx.open('A');
  const send = ctx.fetch;
  ctx.fetch = (...args) => ctx.calls.length ? Promise.reject(new Error('Busy')) : send(...args);
  const notices = [];
  ctx.toast = (...args) => notices.push(args);
  await ctx.analyzeSelectedChapters();
  assert.ok(ctx.rendered);
  assert.match(notices.at(-1)[0], /Incomplete: 1\/2/);
  assert.equal(notices.at(-1)[1], 'error');
});

test('pasting new material releases the previous file and chapter selection',()=>{
  const {ctx,picker}=bookSetup();
  ctx.open('A');
  ctx.fileInput={value:'A'};
  ctx.fileTranscript={text:'old'};
  ctx.clearFileSource();
  assert.equal(ctx.uploadedFile,null);
  assert.equal(ctx.fileTranscript,null);
  assert.equal(ctx.window._bookChapters,null);
  assert.equal(picker.innerHTML,'');
  assert.equal(ctx.fileInput.value,'');
});

test('manual browser language stays with the recording and resets on replacement',()=>{
  const {ctx,nodes}=bookSetup();
  nodes.speechLanguage={value:'ru'};
  ctx.uploadedFile=null;
  const a={name:'A.wav',size:10};
  ctx.selectFile(a);
  assert.equal(nodes.speechLanguage.value,'ru');
  ctx.selectFile({name:'B.wav',size:10});
  assert.equal(nodes.speechLanguage.value,'');
  nodes.speechLanguage.value='en';
  ctx.uploadedFile=null;
  nodes.urlInput.value='https://example.invalid/audio';
  ctx.selectFile(a);
  assert.equal(nodes.speechLanguage.value,'');
});
