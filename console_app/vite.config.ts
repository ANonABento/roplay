// The console app. `npm run build` writes next.html + next-*.js/css flat into the console's static/ (the Thor serves
// files, never node). `npm run dev` serves it on :5175 against a console on :8799 (scripts/console_fake.sh 8799).
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import zlib from 'node:zlib'
import path from 'node:path'

const OUT = path.resolve(__dirname, '../roplay/runtime/g2/console/static')
const BACKEND = process.env.CONSOLE_URL || 'http://127.0.0.1:8799'

// the build's own output folder (--outDir included): a build into /tmp (a size study) never empties static/ (r3)
let out = OUT
const nextOnly: Plugin = {
  name: 'next-only', apply: 'build',
  configResolved(c) { out = path.resolve(c.root, c.build.outDir) },
  buildStart() { if (fs.existsSync(out)) for (const f of fs.readdirSync(out)) if (/^next[-.]/.test(f)) fs.rmSync(path.join(out, f)) },
  closeBundle() {
    for (const f of fs.readdirSync(out)) if (/^next-.*\.(js|css)$/.test(f))
      fs.writeFileSync(path.join(out, f + '.gz'), zlib.gzipSync(fs.readFileSync(path.join(out, f)), { level: 9 }))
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
    proxy: Object.fromEntries(['/ws', '/feed', '/static', '/replies', '/sight', '/runs', '/looks', '/v3/', '/ramp', '/factory', '/library', '/bench'].map(p => [p, {
      target: BACKEND, ws: p === '/ws' || p === '/feed' || p === '/v3/', changeOrigin: true, headers: { origin: BACKEND },
    }])),
  },
}))
