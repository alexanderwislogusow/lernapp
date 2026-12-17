const C='lernapp-v30';
const ASSETS=['./','./index.html','./manifest.json',
'./stimmen-deutsch.js',
'./stimmen-eule-1.js','./stimmen-eule-2.js','./stimmen-eule-3.js',
'./stimmen-englisch-1.js','./stimmen-englisch-2.js','./stimmen-englisch-3.js',
'./stimmen-lesen-1.js','./stimmen-lesen-2.js',
'./stimmen-gedicht.js'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(ASSETS)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{e.respondWith(fetch(e.request).then(r=>{const cp=r.clone();caches.open(C).then(c=>c.put(e.request,cp));return r}).catch(()=>caches.match(e.request)))});
