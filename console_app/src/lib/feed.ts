/* Robot data (/feed): joint states, odometry, camera frames. Its own socket, never the safety one.
   The page asks only for what is on screen: each pane registers a want while it is mounted and the
   tab is visible; nothing is read on the robot for anything else. The robot sends the GDK's own
   bytes; decoding JPEGs, colouring depth and the 3D model all happen here on the laptop. */
import { now } from './store'
import { decodeRZ16 } from '../world/decode'
import { isLidar } from './lidar'

export interface Want { hz?: number; cams?: Record<string, number>; depth?: number; odom?: boolean; lidar?: { hz: number; stride: number; mm16?: boolean }; zdepth?: boolean }  // zdepth: the depth as RZ16 (console v3)
type Listener = () => void

export const CAMS = ['head', 'left', 'right', 'depth', 'stereo_l', 'stereo_r', 'lidar_f', 'lidar_b'] as const  // feed.py's camera numbers
export type Cam = typeof CAMS[number]
export interface CamState { busy: boolean; pending: ArrayBuffer | null; bmp: ImageBitmap | null; times: number[]; age: number | null; depth?: { w: number; h: number; data: Uint16Array; stamp: number } | null }

class Feed {
  up = false
  names: string[] | null = null
  q: number[] | null = null
  qAt = 0
  odom: { p: number[]; q: number[] } | null = null
  cams: Record<string, CamState> = Object.fromEntries(CAMS.map(c => [c, { busy: false, pending: null, bmp: null, times: [], age: null }]))
  private ws: WebSocket | null = null
  private rx = 0  // camera bytes received on this socket: acked after each frame, so the console keeps few in flight (r3)
  private sent = ''
  private wants = new Map<symbol, () => Want>()
  private on = { q: new Set<Listener>(), names: new Set<Listener>(), odom: new Set<Listener>(), frame: new Set<(cam: Cam) => void>(), lidar: new Set<(cam: Cam, buf: ArrayBuffer) => void>() }

  connect() {
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/feed')
    ws.binaryType = 'arraybuffer'; this.ws = ws
    ws.onopen = () => { this.up = true; this.sent = ''; this.rx = 0; this.update() }
    ws.onclose = () => { this.up = false; this.ws = null; setTimeout(() => this.connect(), 1000) }
    ws.onmessage = e => {
      if (typeof e.data !== 'string') {
        // the ack: the console sends the next frame only while few bytes are unacked (feedlink MAX_INFLIGHT), so a slow
        // link holds at most a fraction of a second of frames, and the gate / refusal messages sharing the ssh tunnel
        // never queue behind seconds of camera bytes (r3 speed)
        this.rx += (e.data as ArrayBuffer).byteLength
        ws.send(`{"ack":${this.rx}}`)
        this.onFrame(e.data); return
      }
      const m = JSON.parse(e.data)
      if (m.t === 'q') { this.q = m.q; this.qAt = performance.now(); this.on.q.forEach(f => f()) }
      else if (m.t === 'names') { this.names = m.joints; this.on.names.forEach(f => f()) }
      else if (m.t === 'odom') { this.odom = m; this.on.odom.forEach(f => f()) }
    }
  }

  /** A pane asks for data while it is on screen. Returns the release. */
  want(fn: () => Want): () => void {
    const k = Symbol(); this.wants.set(k, fn); this.update()
    return () => { this.wants.delete(k); this.update() }
  }
  update() {
    const w: Want = { hz: 0, cams: {}, depth: 0, odom: false }
    if (document.visibilityState === 'visible') for (const fn of this.wants.values()) {
      const x = fn()
      w.hz = Math.max(w.hz!, x.hz || 0); w.depth = Math.max(w.depth!, x.depth || 0); w.odom ||= !!x.odom
      if (x.zdepth) w.zdepth = true
      if (x.lidar) w.lidar = { hz: Math.max(w.lidar?.hz ?? 0, x.lidar.hz), stride: Math.min(w.lidar?.stride ?? x.lidar.stride, x.lidar.stride), mm16: true }  // the fastest asked for; mm (half the bytes)
      for (const [c, f] of Object.entries(x.cams || {})) w.cams![c] = Math.max(w.cams![c] || 0, f)
    }
    const s = JSON.stringify(w)
    if (s === this.sent || !this.up || !this.ws) return
    this.sent = s; this.ws.send(JSON.stringify({ want: w }))
  }

  sub(kind: 'q' | 'names' | 'odom', f: Listener): () => void { this.on[kind].add(f); return () => { this.on[kind].delete(f) } }
  subFrame(f: (cam: Cam) => void): () => void { this.on.frame.add(f); return () => { this.on.frame.delete(f) } }
  subLidar(f: (cam: Cam, buf: ArrayBuffer) => void): () => void { this.on.lidar.add(f); return () => { this.on.lidar.delete(f) } }

  /** The arm joints now, or null when there is no fresh reading. */
  armsNow(): Record<string, number> | null {
    if (!this.names || !this.q || performance.now() - this.qAt > 5000) return null
    const o: Record<string, number> = {}
    this.names.forEach((n, i) => { o[n] = this.q![i] })
    return o
  }
  fps(cam: Cam): number { const t = this.cams[cam].times; return t.length > 1 ? (t.length - 1) * 1000 / (t[t.length - 1] - t[0]) : 0 }
  fresh(cam: Cam, ms = 2000): boolean { const t = this.cams[cam].times; return !!t.length && performance.now() - t[t.length - 1] < ms }

  private onFrame(buf: ArrayBuffer) {
    const dv = new DataView(buf), cam = CAMS[dv.getUint8(0)]
    if (!cam) return
    const enc = dv.getUint8(21)
    if (isLidar(enc)) {  // LiDAR points: every n-th point's xyz in the LiDAR's own frame
      const st = this.cams[cam], t = performance.now()
      st.times.push(t); while (st.times.length && t - st.times[0] > 3000) st.times.shift()
      st.age = Math.round((now() - Number(dv.getBigUint64(1, true)) / 1e9) * 1000)
      this.on.lidar.forEach(f => f(cam, buf)); return
    }
    const st = this.cams[cam]; st.pending = buf
    if (!st.busy) this.drawNext(cam)
  }
  private async drawNext(cam: Cam) {
    const st = this.cams[cam], buf = st.pending
    st.pending = null
    if (!buf) return
    st.busy = true
    try {
      const dv = new DataView(buf), ts = Number(dv.getBigUint64(1, true)) / 1e9, w = dv.getUint16(17, true), h = dv.getUint16(19, true), enc = dv.getUint8(21)
      let bmp: ImageBitmap
      if (enc === 0) bmp = await createImageBitmap(new Blob([new Uint8Array(buf, 22)], { type: 'image/jpeg' }))
      else {  // the head depth: raw Z16 (enc 1) or, for a v3 page, RZ16 (enc 3); the values are kept for the 3D world
        const d = enc === 3 ? (await decodeRZ16(new Uint8Array(buf, 22))).data : new Uint16Array(buf, 22, w * h)
        st.depth = { w, h, data: d, stamp: ts }
        bmp = await createImageBitmap(depthImage(d, w, h))
      }
      st.bmp?.close(); st.bmp = bmp
      const t = performance.now(); st.times.push(t)
      while (st.times.length && t - st.times[0] > 2000) st.times.shift()
      st.age = Math.round((now() - ts) * 1000)
      this.on.frame.forEach(f => f(cam))
    } catch { /* a bad frame: drop it */ }
    st.busy = false
    if (st.pending) this.drawNext(cam)
  }
}

let TURBO: Uint8ClampedArray | null = null
function turbo() {  // Google's Turbo colour map, polynomial fit
  const L = new Uint8ClampedArray(256 * 4)
  for (let i = 0; i < 256; i++) {
    const x = i / 255
    const r = 34.61 + x * (1172.33 + x * (-10793.56 + x * (33300.12 + x * (-38394.49 + x * 14825.05))))
    const g = 23.31 + x * (557.33 + x * (1225.33 + x * (-3574.96 + x * (1073.77 + x * 707.56))))
    const b = 27.2 + x * (3211.1 + x * (-15327.97 + x * (27814 + x * (-22569.18 + x * 6838.66))))
    L.set([r, g, b, 255], i * 4)
  }
  return L
}
const DEPTH_NEAR = 300, DEPTH_FAR = 3000  // mm
function depthImage(d: Uint16Array, w: number, h: number): ImageData {
  const img = new ImageData(w, h), o = img.data
  TURBO = TURBO || turbo()
  for (let i = 0; i < d.length; i++) {
    const v = d[i]
    if (!v) { o[i * 4 + 3] = 0; continue }
    const k = Math.max(0, Math.min(255, ((v - DEPTH_NEAR) * 255 / (DEPTH_FAR - DEPTH_NEAR)) | 0)) * 4
    o[i * 4] = TURBO[k]; o[i * 4 + 1] = TURBO[k + 1]; o[i * 4 + 2] = TURBO[k + 2]; o[i * 4 + 3] = 255
  }
  return img
}

export const feed = new Feed()
feed.connect()
setInterval(() => feed.update(), 500)
document.addEventListener('visibilitychange', () => feed.update())
