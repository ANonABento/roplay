/* Navigation: LiDAR obstacles from above, stations, and the checks before a base move. All the maths
   on this laptop: the robot sends every n-th point's xyz in each LiDAR's own frame. Here they are
   placed in base_link with the factory mounts (baked into the model file), the floor and the chassis
   dropped, the robot's own arms filtered out, coloured by height, nearest obstacle per side. Stations
   are odometry poses (reset when the robot restarts). Same rules as the classic page. */
import { feed, type Cam } from './feed'
import { robotView } from './robot3d'
import { get, now } from './store'
import { linkLost } from './link'

export const LIDQ = { low: { hz: 2, stride: 4 }, std: { hz: 5, stride: 2 }, high: { hz: 10, stride: 1 } }
export const FLOOR_Z = 0.08, TOP_Z = 1.9
const PAD = 0.05  // m: points between FLOOR_Z and TOP_Z count as obstacles; the chassis plus this is the robot

type Mat = number[]
export const NAV = {
  mounts: null as Record<string, { R: Mat; t: number[] }> | null, foot: null as number[] | null,
  pts: {} as Record<string, Float32Array>, at: {} as Record<string, number>, self: {} as Record<string, number | null>,
  trail: [] as [number, number][], dirty: true, loading: false,
}
export function qmat(q: number[]): Mat {
  const [x, y, z, w] = q
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
}
async function loadMounts() {
  const model = get().model
  if (NAV.mounts || NAV.loading || !model) return
  NAV.loading = true
  try {
    const m = await (await fetch('/static/' + model)).json()
    const mounts: Record<string, { R: Mat; t: number[] }> = {}
    for (const [k, v] of Object.entries((m.sensors || {}) as Record<string, { q: number[]; t: number[] }>)) mounts[k] = { R: qmat(v.q), t: v.t }
    NAV.mounts = mounts; NAV.foot = m.footprint || [-.38, .38, -.32, .32]; NAV.dirty = true
  } catch { /* tried again with the next sweep */ }
  NAV.loading = false
}

function onLidar(cam: Cam, buf: ArrayBuffer) {
  if (!NAV.mounts || !NAV.mounts[cam]) { loadMounts(); return }
  const dv = new DataView(buf), n = dv.getUint16(17, true)
  const raw = new Float32Array(buf.slice(22, 22 + n * 12)), M = NAV.mounts[cam], R = M.R, T = M.t, f = NAV.foot!, out = new Float32Array(n * 3)
  const SB = robotView.selfBoxes(0.05)
  let k = 0, self = 0
  for (let i = 0; i < n; i++) {
    const x = raw[i * 3], y = raw[i * 3 + 1], z = raw[i * 3 + 2]
    if (!(x || y || z) || x !== x) continue
    const bx = R[0] * x + R[1] * y + R[2] * z + T[0], by = R[3] * x + R[4] * y + R[5] * z + T[1], bz = R[6] * x + R[7] * y + R[8] * z + T[2]
    if (bz < FLOOR_Z || bz > TOP_Z) continue
    if (bx > f[0] - PAD && bx < f[1] + PAD && by > f[2] - PAD && by < f[3] + PAD) continue  // the chassis itself
    if (SB) {  // arms, torso, head
      let mine = false
      for (const b of SB) if (bx > b[0] && bx < b[3] && by > b[1] && by < b[4] && bz > b[2] && bz < b[5]) { mine = true; break }
      if (mine) { self++; continue }
    }
    out[k++] = bx; out[k++] = by; out[k++] = bz
  }
  NAV.pts[cam] = out.subarray(0, k); NAV.at[cam] = performance.now(); NAV.self[cam] = SB ? self : null; NAV.dirty = true
}
feed.subLidar(onLidar)

export interface OdomPose { x: number; y: number; yaw: number; R: Mat; p: number[] }
/** odom's pose in base_link -> the base in odom; null while Odometry is off. */
export function odomPose(): OdomPose | null {
  const o = feed.odom
  if (!get().odom || !o || !o.q) return null
  const R = qmat(o.q), p = o.p
  const x = -(R[0] * p[0] + R[3] * p[1] + R[6] * p[2]), y = -(R[1] * p[0] + R[4] * p[1] + R[7] * p[2])
  return { x, y, yaw: -Math.atan2(R[3], R[0]), R, p }
}
/** A point in odom -> base_link. */
export const toBase = (o: OdomPose, x: number, y: number): [number, number] => [o.R[0] * x + o.R[1] * y + o.p[0], o.R[3] * x + o.R[4] * y + o.p[1]]

export type Side = 'front' | 'back' | 'left' | 'right'
export function clearance(): Record<Side, number> | null {
  const f = NAV.foot
  if (!f) return null
  const c = { front: Infinity, back: Infinity, left: Infinity, right: Infinity }
  for (const a of Object.values(NAV.pts)) for (let i = 0; i < a.length; i += 3) {
    const x = a[i], y = a[i + 1], inX = y > f[2] && y < f[3], inY = x > f[0] && x < f[1]
    if (inX && x >= f[1]) c.front = Math.min(c.front, x - f[1]); else if (inX && x <= f[0]) c.back = Math.min(c.back, f[0] - x)
    else if (inY && y >= f[3]) c.left = Math.min(c.left, y - f[3]); else if (inY && y <= f[2]) c.right = Math.min(c.right, f[2] - y)
  }
  return c
}
export const lidarFresh = (ms: number) => (['lidar_f', 'lidar_b'] as const).every(k => NAV.at[k] && performance.now() - NAV.at[k] < ms)

/* Driving: one gated base move per 1 s hold, only from START. The robot does the safety (gate,
   dead-man, the vendor's obstacle stop); this page refuses a step its LiDAR view says won't fit, and
   drives only while it can see. */
export const TURN = 15, MARGIN = 0.15, TURN_CLEAR = 0.2
export const DIRS: Record<string, [number, number, number, Side?]> = { f: [1, 0, 0, 'front'], b: [-1, 0, 0, 'back'], l: [0, 1, 0, 'left'], r: [0, -1, 0, 'right'], ccw: [0, 0, TURN], cw: [0, 0, -TURN] }
const wrapA = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))

export function driveBlock(): string | null {
  const s = get(), R = s.health.robot || {}, pw = R.power || {}, gate = s.gate
  if (linkLost()) return 'no link'
  if (s.session.homing) return s.session.homing === 'driving the base' ? '' : `busy: ${s.session.homing}`
  if (!gate || gate[0] !== 'start') return gate && gate[0] === 'stop' ? 'STOPPED: RESET first' : gate && gate[0] === 'pause' ? 'PAUSED' : 'a task is running: drive only from READY'
  if (pw.plug === 1) return 'unplug the charger to drive'
  if (R.feed !== 'running') return 'no robot data'
  if (!lidarFresh(2000)) return 'no LiDAR view: no driving blind'
  return null
}
export function stepBlock(d: string, step: number): string | null {
  const c = clearance()
  if (!c) return 'no clearance yet'
  const v = DIRS[d], all = Math.min(c.front, c.back, c.left, c.right)
  if (v[2]) return all < TURN_CLEAR ? `too close to turn (${all.toFixed(2)} m)` : null
  const room = c[v[3]!]
  return room < step + MARGIN ? `${v[3]}: ${room.toFixed(2)} m clear, a ${step * 100} cm step needs ${(step + MARGIN).toFixed(2)}` : null
}
export function stationBlock(n: string): string | null {
  const st = (get().setup.stations as any || {})[n], p = odomPose(), boot = get().setup.boot
  if (!st) return 'no such station'
  if (!p) return 'turn Odometry on'
  if (st.boot && boot && st.boot !== boot) return 'saved before the robot restarted'
  const dx = Math.cos(p.yaw) * (st.x - p.x) + Math.sin(p.yaw) * (st.y - p.y), dy = -Math.sin(p.yaw) * (st.x - p.x) + Math.cos(p.yaw) * (st.y - p.y)
  const dist = Math.hypot(dx, dy), c = clearance()
  if (dist > 2) return `${dist.toFixed(2)} m away: at most 2 m`
  const side: Side = Math.abs(dx) >= Math.abs(dy) ? (dx > 0 ? 'front' : 'back') : (dy > 0 ? 'left' : 'right')
  if (c && dist >= 0.01 && c[side] < dist + MARGIN) return `${side}: ${c[side].toFixed(2)} m clear, the station is ${dist.toFixed(2)} m away`
  if (c && Math.abs(wrapA(st.yaw - p.yaw)) > 0.035 && Math.min(c.front, c.back, c.left, c.right) < TURN_CLEAR) return 'too close to turn there'
  return null
}
export const recentDrive = () => { const d = get().lastDrive; return d && now() - d.at < 120 ? d : null }
