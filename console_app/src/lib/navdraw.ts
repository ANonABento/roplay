/* The map from above, drawn on a canvas: +x ahead = up. Range rings, the odometry trail and stations (when odometry
   is on), both LiDARs' points coloured by height, the robot's footprint. Colours come from the canvas's own CSS
   variables (--line, --faint, --mute, --sub, --ink), so the same drawing serves a light pane and the dark world. */
import { FLOOR_Z, NAV, odomPose, toBase, TOP_Z } from './nav'

const hcol = (z: number) => { const t = Math.max(0, Math.min(1, (z - FLOOR_Z) / (TOP_Z - FLOOR_Z))); return `hsl(${200 - t * 200},80%,${45 + t * 5}%)` }

export function drawMap(cv: HTMLCanvasElement, range: number, stations: Record<string, any>, boot: string | undefined, names = true) {
  const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr)
  if (!W || !H) return
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H }
  const g = cv.getContext('2d')!, cx = W / 2, cy = H / 2, s = Math.min(W, H) / 2 / range, css = getComputedStyle(cv)
  const P = (x: number, y: number): [number, number] => [cx - y * s, cy - x * s]  // base_link: +x ahead = up, +y left = left
  g.clearRect(0, 0, W, H); g.lineWidth = dpr; g.font = `${(names ? 11 : 9) * dpr}px JetBrains Mono, monospace`
  g.strokeStyle = css.getPropertyValue('--line'); g.fillStyle = css.getPropertyValue('--faint')
  for (let r = 1; r <= range; r += range > 6 ? 2 : 1) { g.beginPath(); g.arc(cx, cy, r * s, 0, 7); g.stroke(); if (names) g.fillText(r + ' m', cx + 3 * dpr, cy - r * s - 3 * dpr) }
  const o = odomPose()
  if (o) {
    const tr = NAV.trail, l = tr[tr.length - 1]
    if (!l || Math.hypot(l[0] - o.x, l[1] - o.y) > 0.02) { tr.push([o.x, o.y]); if (tr.length > 2000) tr.shift() }
    g.strokeStyle = css.getPropertyValue('--mute'); g.beginPath()
    tr.forEach(([x, y], i) => { const [a, b] = P(...toBase(o, x, y)); if (i) g.lineTo(a, b); else g.moveTo(a, b) }); g.stroke()
    for (const [n, st] of Object.entries(stations)) {
      if (st.boot && boot && st.boot !== boot) continue
      const [bx, by] = toBase(o, st.x, st.y), [a, b] = P(bx, by), h = st.yaw - o.yaw
      g.fillStyle = g.strokeStyle = '#7c3aed'
      g.beginPath(); g.arc(a, b, 5 * dpr, 0, 7); g.fill(); g.beginPath(); g.moveTo(a, b); g.lineTo(a - Math.sin(h) * 14 * dpr, b - Math.cos(h) * 14 * dpr); g.stroke()
      if (names) g.fillText(n, a + 7 * dpr, b - 7 * dpr)
    }
  }
  const fresh = performance.now() - 3000
  for (const [cam, a] of Object.entries(NAV.pts)) {
    if (NAV.at[cam] < fresh) continue
    for (let i = 0; i < a.length; i += 3) { const [px, py] = P(a[i], a[i + 1]); if (px < 0 || py < 0 || px > W || py > H) continue; g.fillStyle = hcol(a[i + 2]); g.fillRect(px - dpr, py - dpr, 2 * dpr, 2 * dpr) }
  }
  const f = NAV.foot || [-.38, .38, -.32, .32], [x0, y0] = P(f[1], f[3]), [x1, y1] = P(f[0], f[2])
  g.fillStyle = css.getPropertyValue('--sub'); g.strokeStyle = css.getPropertyValue('--ink'); g.fillRect(x0, y0, x1 - x0, y1 - y0); g.strokeRect(x0, y0, x1 - x0, y1 - y0)
  g.beginPath(); g.moveTo(cx, y0 + 4 * dpr); g.lineTo(cx - 6 * dpr, y0 + 14 * dpr); g.lineTo(cx + 6 * dpr, y0 + 14 * dpr); g.closePath(); g.fillStyle = css.getPropertyValue('--ink'); g.fill()
}
