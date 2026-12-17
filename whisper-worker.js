/* Version 34: eigene Spracherkennung im Web Worker.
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

async function loadModel() {
  if (asr) return asr;
  if (loading) return loading;
  await prepareWasmPaths();
  loading = pipeline(
    'automatic-speech-recognition',
    'Xenova/whisper-base',
    {
      dtype: 'q8',
      device: 'wasm',
      progress_callback: (p) => {
        self.postMessage({ type: 'progress', progress: p });
      },
    }
  ).then((pipe) => {
    asr = pipe;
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
      await loadModel();
      self.postMessage({ type: 'loaded', ms: Date.now() - t0 });
      return;
    }
    if (msg.type === 'transcribe') {
      const pipe = await loadModel();
      const t0 = Date.now();
      const audio = msg.audio instanceof Float32Array
        ? msg.audio
        : new Float32Array(msg.audio);
      const result = await pipe(audio, {
        language: 'german',
        task: 'transcribe',
        repetition_penalty: 1.3,
        no_repeat_ngram_size: 3,
      });
      self.postMessage({
        type: 'result',
        id: msg.id,
        text: (result && result.text ? result.text : '').trim(),
        ms: Date.now() - t0,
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
