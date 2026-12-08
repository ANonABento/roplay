/* How long the live projection takes on the laptop (docs/research/console_live_masks.md): 6 items into the live head
   camera, each checked against a 320x200 live depth. Run: npx vitest run src/next/project.bench.test.ts */
import { describe, expect, it } from 'vitest'
import { liveItems } from './project'
import type { M4 } from '../v3/geom'
import type { Scene } from '../v3/types'

const cam: M4 = [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.6], [0, 0, 0, 1]]
const K = [305.5, 305.4, 319.6, 200.6], lens = [0.1, -0.05, 0.001, 0.001, 0.01]
const sc: Scene = { table: { near_x: 0.6, height: 0.5, depth: 0.8, length: 1.2, y: 0 },
  items: Array.from({ length: 6 }, (_, i) => ({ name: 'obj_' + i, shape: i % 2 ? 'cylinder' : 'box', dims: i % 2 ? [0.04, 0.12] : [0.07, 0.07, 0.07], x: 0.8 + 0.05 * i, y: -0.25 + 0.1 * i, yaw: 0.3 * i })) }
const depth = { w: 320, h: 200, data: new Uint16Array(320 * 200).map((_, i) => 800 + (i % 400)) }

describe('live projection cost', () => {
  it('6 items, 320x200 depth: well under a frame', () => {
    for (let i = 0; i < 50; i++) liveItems(sc, cam, cam, K, lens, [640, 400], depth, 0.001)  // warm
    const n = 500, t0 = performance.now()
    for (let i = 0; i < n; i++) liveItems(sc, cam, cam, K, lens, [640, 400], depth, 0.001)
    const ms = (performance.now() - t0) / n
    console.log(`liveItems: ${ms.toFixed(3)} ms per call (6 items, 320x200 depth)`)
    expect(ms).toBeLessThan(16)
  })
  it('for the proposal: a light Mac-side tracker (NCC template match of a 40x40 mask crop, ±16 px, 320x200 grey)', () => {
    const W = 320, H = 200, img = new Float32Array(W * H).map((_, i) => Math.sin(i * 0.37) * 50 + (i % W))
    const T = 40, R = 16, tpl = new Float32Array(T * T)
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) tpl[y * T + x] = img[(80 + y) * W + 140 + x]
    let mt = 0; for (const v of tpl) mt += v; mt /= tpl.length
    let st = 0; for (const v of tpl) st += (v - mt) ** 2
    const track = (cx: number, cy: number) => {
      let best = -2, bx = 0, by = 0
      for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        let m = 0
        for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) m += img[(cy + dy + y) * W + cx + dx + x]
        m /= T * T
        let num = 0, si = 0
        for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) { const a = img[(cy + dy + y) * W + cx + dx + x] - m; num += a * (tpl[y * T + x] - mt); si += a * a }
        const c = num / Math.sqrt(si * st + 1e-9)
        if (c > best) { best = c; bx = dx; by = dy }
      }
      return [bx, by, best]
    }
    track(140, 80)
    const n = 20, t0 = performance.now()
    for (let i = 0; i < n; i++) expect(track(140, 80).slice(0, 2)).toEqual([0, 0])
    console.log(`NCC track: ${((performance.now() - t0) / n).toFixed(2)} ms per item per frame (40x40, ±16 px)`)
  })
})
