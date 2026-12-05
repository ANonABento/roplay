// The console app. `npm run dev` serves it on :5173 against a console server on :8799
// (python -m roplay.runtime.g2.console.server --port 8799 --fake-feed). `npm run build` writes the
// bundle flat into the console's static/ (v2.html + v2-*.js/css): the Thor serves files, never node.
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import zlib from 'node:zlib'
import path from 'node:path'

const OUT = path.resolve(__dirname, '../roplay/runtime/g2/console/static')
const BACKEND = process.env.CONSOLE_URL || 'http://127.0.0.1:8799'

// static/ also holds three.js and the robot model: only our own old build files are removed
const dropOldBuild: Plugin = {
  name: 'drop-old-build', apply: 'build',
  buildStart() { for (const f of fs.readdirSync(OUT)) if (/^v2[-.]/.test(f)) fs.rmSync(path.join(OUT, f)) },
  // the console serves a .gz copy as is when the browser takes gzip (as for three.js and the model)
  closeBundle() {
    for (const f of fs.readdirSync(OUT)) if (/^v2-.*\.(js|css)$/.test(f))
      fs.writeFileSync(path.join(OUT, f + '.gz'), zlib.gzipSync(fs.readFileSync(path.join(OUT, f)), { level: 9 }))
  },
}

export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/static/' : '/',
  plugins: [react(), dropOldBuild],
  build: {
    outDir: OUT, emptyOutDir: false, assetsDir: '', target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 1000,  // one file, cached for good
    rollupOptions: {
      input: { app: path.resolve(__dirname, 'v2.html') },
      output: { entryFileNames: 'v2-[name]-[hash].js', chunkFileNames: 'v2-[name]-[hash].js', assetFileNames: 'v2-[name]-[hash][extname]' },
    },
  },
  server: {
    port: 5173, strictPort: true, open: '/v2.html',
    // the console only takes its own origin on the sockets: say we are it
    proxy: Object.fromEntries(['/ws', '/feed', '/static', '/replies', '/runs', '/looks'].map(p => [p, {
      target: BACKEND, ws: p === '/ws' || p === '/feed', changeOrigin: true, headers: { origin: BACKEND },
    }])),
  },
}))
