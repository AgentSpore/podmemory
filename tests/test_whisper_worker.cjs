const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/podmemory/static/whisper-worker.js'), 'utf8');
const rate = 16000;

function worker(transcribe, tokens = [], schedule = setTimeout) {
  const events = [], windows = [];
  let loads = 0;
  const asr = Object.assign(transcribe, {
    processor: async audio => {
      windows.push(audio.length);
      return {input_features: audio};
    },
    model: {
      generation_config: {decoder_start_token_id: 1, lang_to_id: {'<|ru|>': 2, '<|en|>': 3}},
      async generate() { return {tolist: () => [[1n, tokens.shift()]]}; },
    },
  });
  const ctx = vm.createContext({Float32Array, setTimeout:schedule, postMessage: value => events.push(structuredClone(value))});
  vm.runInContext(source, ctx);
  ctx.loadWhisper = async () => { loads++; return asr; };
  return {events, windows, loads: () => loads, send: (audio, language = '') => ctx.onmessage({data: {audio, language}})};
}

test('split on a quiet pause, preserve every sample, await each result, reuse the model', async () => {
  const audio = new Float32Array(50 * rate).fill(0.1);
  audio.fill(0, 20 * rate, 21 * rate);
  let length = 0, pending = false;
  const w = worker(async (part, options) => {
    assert.equal(pending, false);
    pending = true;
    assert.equal(options.language, 'ru');
    assert.equal(options.task, 'transcribe');
    assert.equal(options.chunk_length_s, undefined);
    assert.ok(part.length <= 28 * rate);
    assert.deepEqual(part, audio.subarray(length, length + part.length));
    length += part.length;
    await Promise.resolve();
    pending = false;
    return {text: ' раз '};
  }, [2n]);
  await w.send(audio.slice());
  assert.equal(length, audio.length);
  assert.ok(w.events[0].seconds >= 20 && w.events[0].seconds <= 21);
  assert.deepEqual(w.events.at(-2), {type:'progress', seconds:50, total:50});
  assert.deepEqual(w.events.at(-1), {type:'done', text:'раз раз раз', language:'ru'});
  length = 0;
  await w.send(audio.slice(), 'ru');
  assert.equal(w.loads(), 1);
  assert.equal(w.windows.length, 1);
});

test('retry an unknown language on a different window, never force English', async () => {
  const w = worker(async () => ({text:'hello'}), [99n, 3n]);
  await w.send(new Float32Array(rate * 40).fill(0.01));
  assert.deepEqual(w.events.at(-1), {type:'done', text:'hello hello', language:'en'});
  assert.deepEqual(w.windows, [30 * rate, 15 * rate]);
  await w.send(new Float32Array(rate).fill(0.01));
  assert.deepEqual(w.events.at(-1), {type:'error', code:'speechUnknown'});
});

test('manual language bypasses detection and noisy audio loses rumble, retaining speech-band energy', async () => {
  const audio = Float32Array.from({length:rate}, (_, i) => 0.1 + 0.03 * Math.sin(i * Math.PI / 8));
  const w = worker(async (part, options) => {
    assert.equal(options.language, 'zh');
    const tail = part.subarray(rate / 2);
    assert.ok(Math.abs(tail.reduce((a,b) => a+b, 0) / tail.length) < 0.001);
    assert.ok(Math.max(...tail) > 0.025);
    return {text:'你好'};
  });
  await w.send(audio, 'zh');
  assert.equal(w.windows.length, 0);
  assert.equal(w.events.at(-1).text, '你好');
});

test('reject overlapping work and hide model errors without returning partial transcripts', async () => {
  const w = worker(async () => { throw Error('private data'); });
  const audio = new Float32Array(rate).fill(0.01);
  const first = w.send(audio, 'ru');
  await w.send(audio, 'en');
  await first;
  assert.deepEqual(w.events, Array(2).fill({type:'error', code:'failed'}));
  assert.equal(w.loads(), 1);
});

test('empty samples do not download a model', async () => {
  const w = worker(async () => ({text:'impossible'}));
  await w.send(new Float32Array());
  assert.deepEqual(w.events, [{type:'error', code:'failed'}]);
  assert.equal(w.loads(), 0);
});

test('exact boundary and silent result do not fabricate a transcript', async () => {
  const w = worker(async audio => {
    assert.equal(audio.length, rate * 28);
    return {text:' '};
  });
  await w.send(new Float32Array(rate * 28), 'en');
  assert.deepEqual(w.events, [
    {type:'progress', seconds:28, total:28},
    {type:'error', code:'speechUnknown'},
  ]);
});

test('yield between windows before allocating another decoder pass', async () => {
  const calls = [];
  const w = worker(async () => {
    calls.push('decode');
    return {text:'ok'};
  }, [], (resume, delay) => {
    assert.ok(delay > 0);
    calls.push('yield');
    setImmediate(resume);
  });
  await w.send(new Float32Array(40 * rate), 'en');
  assert.deepEqual(calls, ['decode','yield','decode']);
  assert.equal(w.events.at(-1).type,'done');
});
