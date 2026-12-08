// Console v3's bundle (npm run build:v3): v3.html + v3-*.js/css into the console's static/, next to v2's files,
// which it never touches (v2 at / stays exactly as built). `npm run dev:v3` serves it on :5174 against a console
// on :8799 (python -m roplay.runtime.g2.console.server --port 8799 --fake-feed).
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import zlib from 'node:zlib'
import path from 'node:path'

const OUT = path.resolve(__dirname, '../roplay/runtime/g2/console/static')
const BACKEND = process.env.CONSOLE_URL || 'http://127.0.0.1:8799'

const v3Only: Plugin = {
  name: 'v3-only', apply: 'build',
  buildStart() { for (const f of fs.readdirSync(OUT)) if (/^v3[-.]/.test(f)) fs.rmSync(path.join(OUT, f)) },
  closeBundle() {
    for (const f of fs.readdirSync(OUT)) if (/^v3-.*\.(js|css)$/.test(f))
      fs.writeFileSync(path.join(OUT, f + '.gz'), zlib.gzipSync(fs.readFileSync(path.join(OUT, f)), { level: 9 }))
  },
}

export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/static/' : '/',
  plugins: [react(), v3Only],
  build: {
    outDir: OUT, emptyOutDir: false, assetsDir: '', target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 1200,
    rollupOptions: {
      input: { app: path.resolve(__dirname, 'v3.html') },
      output: { entryFileNames: 'v3-[name]-[hash].js', chunkFileNames: 'v3-[name]-[hash].js', assetFileNames: 'v3-[name]-[hash][extname]' },
    },
  },
  server: {
    port: 5174, strictPort: true, open: '/v3.html',
    proxy: Object.fromEntries(['/ws', '/feed', '/static', '/replies', '/runs', '/looks', '/v3/'].map(p => [p, {
      target: BACKEND, ws: p === '/ws' || p === '/feed' || p === '/v3/', changeOrigin: true, headers: { origin: BACKEND },
    }])),
  },
}))
