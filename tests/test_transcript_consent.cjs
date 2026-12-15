const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const source = html.slice(html.indexOf('function selectFile('), html.indexOf('function showChapterPicker('));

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
