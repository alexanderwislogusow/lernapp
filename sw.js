const C='lernapp-v39';
const RUNTIME='lernapp-whisper-runtime-v1';
const ASSETS=['./','./index.html','./manifest.json',
'./whisper-worker.js?v=37','./transformers-lib.js',
'./stimmen-deutsch.js',
'./stimmen-eule-1.js','./stimmen-eule-2.js','./stimmen-eule-3.js',
'./stimmen-englisch-1.js','./stimmen-englisch-2.js','./stimmen-englisch-3.js',
'./stimmen-lesen-1.js','./stimmen-lesen-2.js',
'./stimmen-gedicht.js'];
/* Version 37: cache:'reload', damit kein alter Worker/Index aus dem
   HTTP-Cache in den neuen App-Cache wandert (Handy-Fall 17.12.). */
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(
 ASSETS.map(u=>new Request(u,{cache:'reload'})))).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(
 ks.filter(k=>k!==C&&k!==RUNTIME&&k!=='transformers-cache').map(k=>caches.delete(k))
)).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{
 const url=new URL(e.request.url);
 /* Modell-Dateien verwaltet Transformers.js selbst im
    "transformers-cache" – nicht doppelt in den App-Cache legen. */
 if(url.hostname==='huggingface.co'||url.hostname.endsWith('.hf.co')||
    url.hostname.includes('cdn-lfs')){
  e.respondWith(fetch(e.request));return;
 }
 /* ONNX-WASM einmalig laden, danach offline aus dem Runtime-Cache. */
 if(url.hostname==='cdn.jsdelivr.net'&&url.pathname.includes('onnxruntime-web')){
  e.respondWith(caches.open(RUNTIME).then(async cache=>{
   const hit=await cache.match(e.request);
   if(hit)return hit;
   const res=await fetch(e.request);
   if(res&&res.ok)cache.put(e.request,res.clone());
   return res;
  }));return;
 }
 e.respondWith(fetch(e.request).then(r=>{
  if(e.request.method==='GET'&&url.origin===self.location.origin&&
     !e.request.headers.has('range')){
   const cp=r.clone();caches.open(C).then(c=>c.put(e.request,cp)).catch(()=>{});
  }
  return r;
 }).catch(()=>caches.match(e.request)));
});
