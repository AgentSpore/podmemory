'use strict';

const RATE = 16000;
let busy = false;
/**
 * @typedef {{generation_config:{decoder_start_token_id:number,lang_to_id:Record<string,number>},
 *   generate:(opts:{inputs:unknown,decoder_input_ids:number[],max_new_tokens:number})=>Promise<{tolist:()=>bigint[][]}>}} SpeechModel
 * @typedef {((samples:Float32Array, options:{return_timestamps:false,language:string,task:'transcribe'}) =>
 *   Promise<{text:string}>) & {processor:(samples:Float32Array)=>Promise<{input_features:unknown}>,model:SpeechModel}} Transcriber
 */
/** @type {Transcriber | undefined} */
let cachedModel;

async function loadWhisper() {
  const source = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.1';
  /** @type {{pipeline:(task:'automatic-speech-recognition',model:string,options:{dtype:'q8'})=>Promise<Transcriber>}} */
  const {pipeline} = await import(source);
  return pipeline('automatic-speech-recognition', 'onnx-community/whisper-small', {dtype:'q8'});
}

/** @param {Float32Array} audio @param {number} start @param {number} end @param {number} step */
function frameEnergy(audio, start, end, step) {
  let energy = 0;
  for (let i = start; i < end; i += step) {
    const value = audio[i];
    if (value === undefined) throw new RangeError('Invalid audio window');
    energy += value ** 2;
  }
  return energy;
}

/** @param {Float32Array} audio @param {number} start */
function chunkEnd(audio, start) {
  if (audio.length - start <= 28 * RATE) return audio.length;
  const limit = Math.min(start + 27 * RATE, audio.length - 6 * RATE);
  let min = Infinity, end = limit;
  for (let i = start + 16 * RATE; i <= limit; i += 320) {
    const energy = frameEnergy(audio, i - 2400, i + 2400, 4);
    if (energy <= min) {
      end = i;
      min = energy;
    }
  }
  return end;
}

/** @param {Float32Array} audio */
function reduceRumble(audio) {
  // Leave clean recordings alone. A quiet 20 ms frame indicates a low background floor.
  const limit = Math.min(audio.length, 30 * RATE);
  for (let i = 0; i + 320 <= limit; i += 320) {
    const energy = frameEnergy(audio, i, i + 320, 1);
    if (energy < 320 * 0.002 ** 2) return;
  }
  // One-pole 80 Hz high-pass on the transferred buffer; no speech gate.
  const alpha = Math.exp(-2 * Math.PI * 80 / RATE);
  let previous = 0, output = 0, index = 0;
  for (const sample of audio) {
    output = alpha * (output + sample - previous);
    previous = sample;
    audio[index++] = output;
  }
}

/** @param {Transcriber} asr @param {Float32Array} samples */
async function detectLanguage(asr, samples) {
  const config = asr.model.generation_config;
  const features = await asr.processor(samples);
  const result = await asr.model.generate({
    inputs: features.input_features,
    decoder_input_ids: [config.decoder_start_token_id],
    max_new_tokens: 1,
  });
  const token = Number(result.tolist()[0]?.[1]);
  return Object.entries(config.lang_to_id).find(([,id]) => id === token)?.[0].slice(2, -2);
}

/** @param {Transcriber} asr @param {Float32Array} audio */
async function identify(asr, audio) {
  const first = await detectLanguage(asr, audio.subarray(0, 30 * RATE));
  if (first || audio.length < 6 * RATE) return first;
  const middle = Math.floor(audio.length / 2);
  return detectLanguage(asr, audio.subarray(middle, middle + 15 * RATE));
}

/** @param {Transcriber} asr @param {Float32Array} audio @param {string} language */
async function transcribe(asr, audio, language) {
  const words = [];
  let start = 0;
  while (start < audio.length) {
    const end = chunkEnd(audio, start);
    const result = await asr(audio.slice(start, end), {language, task:'transcribe', return_timestamps:false});
    if (result.text.trim()) words.push(result.text.trim());
    start = end;
    postMessage({type:'progress', seconds:end / RATE, total:audio.length / RATE});
    if (start < audio.length) await new Promise(resolve => setTimeout(resolve, 150));
  }
  return words.join(' ');
}

/** @param {MessageEvent<{audio:Float32Array,language:string}>} event */
globalThis.onmessage = async ({data}) => {
  if (busy || !(data?.audio instanceof Float32Array) || !data.audio.length) {
    postMessage({type:'error', code:'failed'});
    return;
  }
  busy = true;
  try {
    reduceRumble(data.audio);
    cachedModel ??= await loadWhisper();
    const language = data.language || await identify(cachedModel, data.audio);
    if (!language) {
      postMessage({type:'error', code:'speechUnknown'});
      return;
    }
    const text = await transcribe(cachedModel, data.audio, language);
    if (text) postMessage({type:'done', text, language});
    else postMessage({type:'error', code:'speechUnknown'});
  } catch {
    cachedModel = undefined;
    postMessage({type:'error', code:'failed'});
  } finally {
    busy = false;
  }
};
