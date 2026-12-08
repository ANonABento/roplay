// The merged console ("next", npm run build:next): next.html + next-*.js/css into the console's static/, beside v2's and
// v3's files, which it never touches (v2 at / and v3 at /v3 stay exactly as built). Served at /next until the switch.
// `npm run dev:next` serves it on :5175 against a console on :8799 (scripts/console_v3_fake.sh 8799, or --replay DIR).
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import zlib from 'node:zlib'
import path from 'node:path'

const OUT = path.resolve(__dirname, '../roplay/runtime/g2/console/static')
const BACKEND = process.env.CONSOLE_URL || 'http://127.0.0.1:8799'

const nextOnly: Plugin = {
  name: 'next-only', apply: 'build',
  buildStart() { for (const f of fs.readdirSync(OUT)) if (/^next[-.]/.test(f)) fs.rmSync(path.join(OUT, f)) },
  closeBundle() {
    for (const f of fs.readdirSync(OUT)) if (/^next-.*\.(js|css)$/.test(f))
      fs.writeFileSync(path.join(OUT, f + '.gz'), zlib.gzipSync(fs.readFileSync(path.join(OUT, f)), { level: 9 }))
  },
}

export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/static/' : '/',
  plugins: [react(), nextOnly],
  build: {
    outDir: OUT, emptyOutDir: false, assetsDir: '', target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 1400,
    rollupOptions: {
      input: { app: path.resolve(__dirname, 'next.html') },
      output: { entryFileNames: 'next-[name]-[hash].js', chunkFileNames: 'next-[name]-[hash].js', assetFileNames: 'next-[name]-[hash][extname]' },
    },
  },
  server: {
    port: 5175, strictPort: true, open: '/next.html',
    proxy: Object.fromEntries(['/ws', '/feed', '/static', '/replies', '/runs', '/looks', '/v3/', '/replay', '/ramp'].map(p => [p, {
      target: BACKEND, ws: p === '/ws' || p === '/feed' || p === '/v3/', changeOrigin: true, headers: { origin: BACKEND },
    }])),
  },
}))
