const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const html = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/index.html'), 'utf8');
const workerSource = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/whisper-worker.js'), 'utf8');
const pageHelpers = html.slice(html.indexOf('function requiredNode('), html.indexOf('const LANGS ='));
const start = html.indexOf('// Reads the re-analysis stream');
const end = html.indexOf('// ─── Render Results ───');
// Page-level helpers analyze() may call (present once the LLM7 option lands); taken from the page, not stubbed.
const helpers = (html.match(/^const isLLM7 = .*$/m) || [''])[0];
const source = pageHelpers + helpers + '\n' + html.slice(start, end);

const HINT = 'Analysis failed. Try a different model.';
const sse = events => events.map(e => typeof e === 'string' ? e : `data: ${JSON.stringify(e)}\n`).join('');

function streamResponse(body, chunk = 7) {
  const bytes = new TextEncoder().encode(body);
  let i = 0;
  return {
    ok: true,
    json: async () => ({}),
    body: {
      getReader: () => ({
        read: async () => {
          if (i >= bytes.length) return { done: true };
          const value = bytes.slice(i, i + chunk);
          i += chunk;
          return { done: false, value };
        },
      }),
    },
  };
}

// Runs analyze() in a sandbox: the first stream asks for the browser fallback,
// the transcription step is stubbed, and `retry` is the synthetic retry stream.
async function run({ language="", token=13, pasted="", link="https://example.invalid/episode", retry, first, change, repeat, status, model="groq:auto" } = {}) {
  const toasts = [];
  const rendered = [];
  const el = () => ({ disabled: false, style: {}, classList: { add() {}, remove() {} }, textContent: '', innerHTML: '', value: '' });
  const nodes = {};
  const ctx = vm.createContext({
    TextDecoder, TextEncoder, JSON, Math, Error, Date, setTimeout: () => 0,
    document: { getElementById: id => (nodes[id] ||= el()), querySelector: () => null },
    clearTimeout, cancelSpeech:null,
    Worker: class {
      postMessage(data) {
        const scope = vm.createContext({
          Float32Array, setTimeout, pipeline:ctx.pipeline,
          postMessage: message => this.onmessage?.({data:message}),
        });
        vm.runInContext(workerSource + '\nloadWhisper = async () => pipeline;',scope);
        void scope.onmessage({data});
      }
      terminate() {}
    },
    window: {setTimeout:()=>0},
    pipeline: Object.assign(async (_, options) => {
      ctx.speechOptions = options;
      return {text:'synthetic transcript'};
    }, {
      processor: async samples => ({input_features:samples}),
      model: {
        generation_config:{decoder_start_token_id:11,lang_to_id:{'<|en|>':12,'<|ru|>':13,'<|zh|>':14}},
        generate: async options => {
          ctx.detection=options;
          return {tolist:()=>[[11n,BigInt(token)]]};
        },
      },
    }),
    AudioContext: class {
      decodeAudioData() { return { getChannelData: () => new Float32Array(32000) }; }
      close() {}
    },
    publicModel: "apiaifree:free-ai", materialVersion: 0, uploadedFile: null, fileTranscript: null,
    takeConsent: () => ({}), t: k => k, esc: String,
    showTranscriptReview: async text => {
      if (change === 'during') ctx.materialVersion++;
      ctx.reviews = (ctx.reviews || 0) + 1;
      return change === 'empty' ? '' : text;
    },
    toast: (msg, kind) => toasts.push([kind, msg]),
    renderResults: d => rendered.push(d),
    async fetch(url, options) {
      if (url === '/api/analyze-stream') {
        ctx.payload = JSON.parse(options.body);
        ctx.calls = (ctx.calls || 0) + 1;
        if (status && ctx.calls === (first === fallback ? 2 : 1)) return {ok:false,status,body:null};
        return ctx.calls === 1 ? streamResponse(first) : streamResponse(retry);
      }
      return { ok: true, blob: async () => ({ arrayBuffer: async () => new ArrayBuffer(1) }) };
    },
  });
  ctx.window.AudioContext = ctx.AudioContext;
  nodes.urlInput = { ...el(), value: link };
  nodes.pastePanel = {setAttribute(name,value) { this[name] = value; }};
  nodes.pasteInput = { ...el(), value: pasted };
  nodes.speechOptions = {setAttribute(name,value) { this[name] = value; }};
  nodes.speechLanguage = { ...el(), value:language };
  nodes.modelSelect = { ...el(), value: model };
  vm.runInContext(source, ctx);
  const pending = ctx.analyze();
  if (change === 'before') {
    ctx.materialVersion++;
    ctx.document.getElementById('fileStatusText').textContent = 'New file';
  }
  if (repeat) await ctx.analyze();
  await pending;
  return { toasts, rendered, ctx };
}

const fallback = sse([
  { stage: 'fetching', progress: 10, message: 'Fetching' },
  { stage: 'groq_fallback', progress: 40, message: 'fallback', data: { audio_url: '/audio/x' } },
]);

test('an error event on the retry stream keeps its recovery hint', async () => {
  const { toasts, rendered } = await run({
    first: fallback,
    retry: sse([{ stage: 'analyzing', progress: 85, message: 'Analyzing' }, { stage: 'error', progress: 0, message: HINT }]),
  });
  assert.deepEqual(toasts, [['error', HINT]]);
  assert.equal(rendered.length, 0);
});

test('a failed retry never renders a result, even after a done event elsewhere', async () => {
  const { toasts, rendered } = await run({
    first: fallback,
    retry: sse([{ stage: 'error', progress: 0, message: HINT }, { stage: 'done', progress: 100, message: 'Done', data: { title: 'late' } }]),
  });
  assert.equal(rendered.length, 0);
  assert.deepEqual(toasts, [['error', HINT]]);
});

test('a successful retry renders the summary once', async () => {
  const { toasts, rendered, ctx } = await run({
    first: fallback,
    retry: sse(['data: {not json\n', { stage: 'done', progress: 100, message: 'Done', data: { title: 'ok', tldr: 'x' } }]),
  });
  assert.equal(rendered.length, 1);
  assert.equal(ctx.payload.source_type, 'video');
  assert.equal(rendered[0].title, 'ok');
  assert.deepEqual(toasts, [['success', 'analysisComplete']]);
});

test('a retry with no result and no error still reports failure', async () => {
  const { toasts, rendered } = await run({
    first: fallback,
    retry: sse([{ stage: 'analyzing', progress: 85, message: 'Analyzing' }]),
  });
  assert.equal(rendered.length, 0);
  assert.deepEqual(toasts, [['error', 'Analysis failed — no result received']]);
});

test('the direct analysis path still renders its result', async () => {
  const { toasts, rendered, ctx } = await run({
    first: sse([{ stage: 'done', progress: 100, message: 'Done', data: { title: 'direct' } }]),
  });
  assert.equal(ctx.calls, 1);
  assert.equal(rendered[0].title, 'direct');
  assert.deepEqual(toasts, [['success', 'analysisComplete']]);
});

test('provider outage offers a choice without switching or resubmitting', async () => {
  const { ctx, rendered, toasts } = await run({
    first: sse([{stage: 'error', message: HINT, data: {recovery: 'select_provider'}}]),
  });
  assert.equal(ctx.calls, 1);
  assert.equal(ctx.document.getElementById('modelSelect').value, 'groq:auto');
  assert.equal(ctx.document.getElementById('urlInput').value, 'https://example.invalid/episode');
  assert.deepEqual(rendered, []);
  assert.deepEqual(toasts, [['error', 'providerUnavailable']]);
  assert.equal(ctx.document.getElementById('fileStatusText').textContent, 'providerUnavailable');
  assert.equal(ctx.document.getElementById('analyzeBtn').disabled, false);
});

for (const change of ['during', 'before', 'empty']) {
  test('browser transcription stops before resubmission: ' + change, async () => {
    const {ctx, rendered} = await run({first: fallback, change, retry: ''});
    assert.equal(ctx.calls, 1);
    assert.equal(ctx.reviews || 0, change === 'before' ? 0 : 1);
    assert.deepEqual(rendered, []);
    assert.equal(ctx.document.getElementById('analyzeBtn').disabled, false);
  });
}

test('repeated Enter while loading cannot start a second request', async () => {
  const {ctx} = await run({first: sse([{stage: 'error', message: HINT}]), repeat: true, retry: ''});
  assert.equal(ctx.calls, 1);
});

test('a late ordinary analysis cannot replace a newly selected file', async () => {
  const {rendered, toasts, ctx} = await run({
    first: sse([{stage:'done', data:{title:'Previous document'}}]), change:'before',
  });
  assert.deepEqual(rendered, []);
  assert.deepEqual(toasts, [['error', 'materialChanged']]);
  assert.equal(ctx.document.getElementById('analyzeBtn').disabled, false);
});

test('a late error leaves the new file status intact', async () => {
  const {ctx, rendered, toasts} = await run({
    first: sse([{stage:'error', message:HINT}]), change:'before',
  });
  assert.equal(ctx.document.getElementById('fileStatusText').textContent, 'New file');
  assert.deepEqual(rendered, []);
  assert.deepEqual(toasts, [['error', 'materialChanged']]);
});

for (const [status, key] of [[422,'invalidMaterial'],[413,'materialTooLarge'],[429,'analysisBusy'],[503,'analysisOffline']]) {
  test(`HTTP ${status} gives an actionable message on both analysis paths`, async () => {
    for (const first of ['',fallback]) {
      const {ctx, rendered, toasts} = await run({first,status});
      assert.equal(ctx.calls,first ? 2 : 1);
      assert.equal(ctx.document.getElementById('fileStatusText').textContent,key);
      assert.deepEqual(toasts,[['error',key]]);
      assert.equal(rendered.length,0);
      assert.equal(ctx.document.getElementById('analyzeBtn').disabled,false);
    }
  });
}

for (const [message,key] of [
  ['API AI Free is unavailable. Please try again later.', 'publicRetry'],
  ['NO_SUBTITLES: Audio could not be downloaded.', 'missingCaptions'],
]) {
  test(`single public provider keeps link and offers ${key}`,async () => {
    const first=sse([{stage:'error',message}]);
    const {ctx,toasts}=await run({first,model:'apiaifree:free-ai'});
    assert.equal(ctx.document.getElementById('fileStatusText').textContent,key);
    assert.deepEqual(toasts,key==='publicRetry' ? [] : [['error',key]]);
    assert.equal(ctx.calls,1);
    assert.equal(ctx.document.getElementById('urlInput').value,'https://example.invalid/episode');
  });
}

test('pasted text is explicit and never silently mixed with a link', async () => {
  const mixed = await run({pasted:'Sample'});
  assert.equal(mixed.ctx.calls, undefined);
  assert.equal(mixed.ctx.document.getElementById('pastePanel').open,'');
  assert.deepEqual(mixed.toasts,[['error','oneSource']]);
  const {ctx,rendered} = await run({pasted:' Example ',link:'',
    first:sse([{stage:'done',data:{title:'Example'}}])});
  assert.equal(ctx.payload.text,'Example');
  assert.equal(ctx.payload.url,'');
  assert.equal(rendered.length,1);
});

for (const [token,expected] of [[12,'en'],[13,'ru'],[14,'zh']]) {
  test('browser fallback transcribes in detected language '+expected, async ()=>{
    const {ctx}=await run({first:fallback,token,retry:sse([{stage:'done',data:{title:'ok'}}])});
    assert.equal(ctx.detection.max_new_tokens,1);
    assert.deepEqual([...ctx.detection.decoder_input_ids],[11]);
    assert.equal(ctx.speechOptions.language,expected);
    assert.equal(ctx.speechOptions.task,'transcribe');
    assert.equal(ctx.reviews,1);
  });
}
test('explicit language skips detection',async()=>{
  const {ctx}=await run({first:fallback,language:'ru',token:12,retry:sse([{stage:'done',data:{title:'ok'}}])});
  assert.equal(ctx.detection,undefined);
  assert.equal(ctx.speechOptions.language,'ru');
});
test('unknown language never defaults silently to English',async()=>{
  const {ctx,toasts}=await run({first:fallback,token:99});
  assert.equal(ctx.calls,1);
  assert.equal(ctx.speechOptions,undefined);
  assert.equal(ctx.document.getElementById('speechOptions').open,'');
  assert.deepEqual(toasts,[['error','speechUnknown']]);
});

for (const reason of ['cancel', 'timeout', 'worker error', 'stale']) {
  test('browser transcription stops on ' + reason + ' without sending text', async () => {
    const {ctx} = await run({link:'', pasted:'test', first:sse([{stage:'done',data:{title:'ok'}}])});
    let worker, timeout;
    ctx.Worker = class {
      postMessage() { worker = this; }
      terminate() { this.closed = true; }
    };
    ctx.window.setTimeout = cb => { timeout = cb; return 0; };
    const pending = ctx.recognizeSpeech(new Float32Array(2), ctx.materialVersion);
    const stop = ctx.document.getElementById('stopSpeech');
    assert.equal(stop.hidden, false);
    worker.onmessage({data:{type:'progress',seconds:10,total:40}});
    assert.equal(ctx.document.getElementById('whisperBar').style.width,'25%');
    if (reason === 'cancel') stop.onclick();
    if (reason === 'timeout') timeout();
    if (reason === 'worker error') worker.onerror();
    if (reason === 'stale') {
      ctx.materialVersion++;
      worker.onmessage({data:{type:'done',text:'outdated',language:'en'}});
    }
    await assert.rejects(pending, reason === 'stale' ? /materialChanged/ :
      reason === 'cancel' ? /speechStopped/ : /speechFailed/);
    assert.equal(worker.closed,true);
    assert.equal(worker.onmessage,null);
    assert.equal(stop.hidden,true);
    assert.equal(ctx.calls,1);
    assert.equal(ctx.reviews,undefined);
  });
}
