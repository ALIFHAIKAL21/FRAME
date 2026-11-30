// FRAME Tablet Service Worker (100% Offline Cache)
const CACHE_NAME = 'frame-tablet-v1';
const ASSETS = [
  './',
  'index.html',
  'css/styles.css',
  'icon.png',
  'manifest.json',
  'js/lightweight-charts.standalone.production.js',
  'data/xauusd_tablet_data.js',
  'data/xauusd_tablet_data.json',
  'js/advisor.js',
  'js/backtest-engine.js',
  'js/app.js'
];

self.addEventListener('install', (e) => {
  e.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      return cache.addAll(ASSETS);
    })
  );
  self.skipWaiting();
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) => {
      return Promise.all(
        keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key))
      );
    })
  );
  self.clients.claim();
});

self.addEventListener('fetch', (e) => {
  e.respondWith(
    caches.match(e.request).then((cached) => {
      return cached || fetch(e.request);
    })
  );
});

