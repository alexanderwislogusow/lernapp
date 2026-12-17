/* Version 37: eigene Spracherkennung im Web Worker.
   Whisper base (q8) über Transformers.js 3.8.1. Das Modell kommt
   einmalig von Hugging Face und bleibt danach im Browser-Cache
   (Cache Storage: "transformers-cache") – offline nutzbar.
   Die Bibliothek liegt lokal in der App, die ONNX-WASM-Datei wird
   einmalig vom CDN geladen und vom Service Worker gecacht. */
import { pipeline, env } from './transformers-lib.js';

env.allowRemoteModels = true;
env.allowLocalModels = false;
env.useBrowserCache = true;
const ORT_BASE =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/';
if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = ORT_BASE;
  env.backends.onnx.wasm.proxy = false;
  /* GitHub Pages kann keine COOP/COEP-Header setzen, also kein
     SharedArrayBuffer: ehrlich ein Thread statt Hänger. */
  env.backends.onnx.wasm.numThreads = 1;
}

let asr = null;
let loading = null;
let loadedDtype = null;
const WORKER_VERSION = '37';

/* Der Service Worker kontrolliert den Worker nicht zuverlaessig,
   deshalb laedt der Worker die ONNX-WASM-Dateien selbst ueber den
   Cache Storage: einmalig vom CDN, danach offline als Blob-URL. */
let wasmReady = null;
async function prepareWasmPaths() {
  if (wasmReady) return wasmReady;
  wasmReady = (async () => {
    const files = {
      mjs: 'ort-wasm-simd-threaded.jsep.mjs',
      wasm: 'ort-wasm-simd-threaded.jsep.wasm',
    };
    const paths = {};
    let cache = null;
    try { cache = await caches.open('lernapp-whisper-runtime-v1'); } catch (e) {}
    for (const [kind, name] of Object.entries(files)) {
      const url = ORT_BASE + name;
      let response = cache ? await cache.match(url) : null;
      if (!response) {
        response = await fetch(url);
        if (!response.ok) throw new Error('WASM-Datei konnte nicht geladen werden: ' + name);
        if (cache) {
          try { await cache.put(url, response.clone()); } catch (e) {}
        }
      }
      const blob = await response.blob();
      paths[kind] = URL.createObjectURL(new Blob([blob], {
        type: kind === 'mjs' ? 'text/javascript' : 'application/wasm',
      }));
      self.postMessage({ type: 'progress', progress: {
        status: 'progress', file: name, loaded: blob.size, total: blob.size,
      }});
    }
    if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
      env.backends.onnx.wasm.wasmPaths = paths;
    }
  })();
  return wasmReady;
}

async function loadModel(dtype) {
  dtype = dtype === 'fp16' ? 'fp16' : 'q8';
  if (asr && loadedDtype === dtype) return asr;
  if (loading) return loading;
  if (asr && asr.dispose) { try { await asr.dispose(); } catch (e) {} asr = null; }
  await prepareWasmPaths();
  loading = pipeline(
    'automatic-speech-recognition',
    'Xenova/whisper-base',
    {
      dtype: dtype,
      device: 'wasm',
      progress_callback: (p) => {
        self.postMessage({ type: 'progress', progress: p });
      },
    }
  ).then((pipe) => {
    asr = pipe;
    loadedDtype = dtype;
    loading = null;
    return pipe;
  }).catch((err) => {
    loading = null;
    throw err;
  });
  return loading;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === 'load') {
      const t0 = Date.now();
      await loadModel(msg.dtype);
      self.postMessage({ type: 'loaded', ms: Date.now() - t0,
        dtype: loadedDtype, worker: WORKER_VERSION });
      return;
    }
    if (msg.type === 'transcribe') {
      const pipe = await loadModel(msg.dtype);
      const t0 = Date.now();
      const audio = msg.audio instanceof Float32Array
        ? msg.audio
        : new Float32Array(msg.audio);
      /* Version 36, gemessen (135 Laeufe, realistisches Audio):
         repetition_penalty 1.3 war der Hauptfehler (Mittel-WER
         36 -> 31 % ohne sie), Beam brachte nichts. Zieltext-Prompt
         hilft stark (harte Kombi 54 -> 8 % WER), aber nur ganz
         ohne Decoder-Bremsen und nur ueber decoder_input_ids
         (prompt_ids allein wird von der Pipeline ignoriert).
         Prompt-Text steht im Ergebnis und wird abgestreift.
         Schleifen-Schutz danach: absurdes Ergebnis -> ohne Prompt
         mit no_repeat_ngram erneut erkennen. Falscher Prompt
         erfindet keinen falschen Text (gemessen). */
      const baseOpts = {
        language: 'german',
        task: 'transcribe',
        no_repeat_ngram_size: 3,
      };
      const stripPrompt = (text) => {
        if (!msg.prompt || !text) return (text || '').trim();
        let out = text.split(msg.prompt).join(' ');
        const words = msg.prompt.split(/\W+/).filter(Boolean);
        if (words.length > 2) {
          const re = new RegExp(words.map(w =>
            w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\W+'), 'gi');
          out = out.replace(re, ' ');
        }
        return out.replace(/\s+/g, ' ').trim();
      };
      const isLoop = (text) => {
        const w = text.toLowerCase().split(/\W+/).filter(Boolean);
        const dur = audio.length / 16000;
        if (w.length > Math.max(45, dur * 5)) return true;
        if (w.length < 24) return false;
        const grams = new Map();
        for (let i = 0; i + 4 <= w.length; i++) {
          const g = w.slice(i, i + 4).join(' ');
          grams.set(g, (grams.get(g) || 0) + 1);
          if (grams.get(g) >= 3) return true;
        }
        return new Set(w).size / w.length < 0.32;
      };
      /* Version 37: Kein stiller Fallback mehr. Alexanders Handy
         lieferte das Ohne-Prompt-Ergebnis ("Blick aufs Weg im
         Haarbrat"), waehrend dieselbe Aufnahme mit Prompt hier
         alle Namen richtig erkennt. Jeder Fallback wird jetzt
         mit Grund in der Diagnose gemeldet. */
      let text = '';
      let usedPrompt = false;
      let fallback = '';
      let raw = '';
      if (!msg.prompt) fallback = 'kein Prompt von der App geschickt';
      else if (!pipe.tokenizer || !pipe.tokenizer.encode) {
        fallback = 'Tokenizer im Worker nicht verfuegbar';
      } else {
        try {
          const promptIds = pipe.tokenizer.encode(msg.prompt).slice(2, -1);
          if (!promptIds.length) throw new Error('Prompt-Tokens leer');
          const result = await pipe(audio, {
            language: 'german',
            task: 'transcribe',
            decoder_input_ids: [50361, ...promptIds, 50258, 50261, 50359, 50363],
          });
          raw = (result && result.text ? result.text : '').trim();
          text = stripPrompt(raw);
          usedPrompt = true;
          if (isLoop(text)) {
            fallback = 'Prompt-Ergebnis als Schleife verworfen';
            text = ''; usedPrompt = false;
          }
        } catch (e) {
          fallback = 'Prompt-Fehler: ' + String((e && e.message) || e);
          text = ''; usedPrompt = false;
        }
      }
      if (!usedPrompt) {
        const result = await pipe(audio, baseOpts);
        raw = (result && result.text ? result.text : '').trim();
        text = raw;
      }
      self.postMessage({
        type: 'result',
        id: msg.id,
        text: text,
        ms: Date.now() - t0,
        diag: {
          worker: WORKER_VERSION,
          dtype: loadedDtype,
          usedPrompt: usedPrompt,
          fallback: fallback,
          raw: raw.slice(0, 400),
        },
      });
      return;
    }
    if (msg.type === 'dispose') {
      if (asr && asr.dispose) {
        try { await asr.dispose(); } catch (e) { /* egal */ }
      }
      asr = null;
      self.postMessage({ type: 'disposed' });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      id: msg.id || null,
      message: String((err && err.message) || err || 'Unbekannter Fehler'),
    });
  }
};
