/* Console v3's own state: the rig, the world (pushed on /v3/ws while the page is visible), the look on show and its
   decoded data, the layers, the chosen pipeline stage, and the arm's recent history for the sparklines. One store: these
   fields live in ../store's own zustand store (beside the safety state: gate, link, session, arm status), so a page has
   one store and one set of subscribers; use3 / set3 / get3 are that store, typed with these fields. */
import type { StoreApi, UseBoundStore } from 'zustand'
import { get as getMain, useStore, type State } from '../store'
import type { ArmLive } from '../arm'
import { decodeRL8, decodeRZ16, type Depth, type Labels } from './decode'
import type { StageId } from './pipeline'
import type { LookMeta, Rig, World } from './types'
import type { TrajFile } from '../planview'
import { runUrl } from '../planview'
import type { ColourMode } from './cloud'

export const LAYERS = ['robot', 'frustum', 'depth', 'lookpts', 'fitted', 'std', 'twin', 'obst', 'ghost', 'path', 'grips', 'lidar', 'map', 'places'] as const
export type LayerId = typeof LAYERS[number]
export const LAYER_NAME: Record<LayerId, string> = {
  robot: 'Robot', frustum: 'Camera', depth: 'Live depth', lookpts: 'Look points', fitted: 'Fitted', std: 'Uncertainty', twin: 'Twin', obst: 'Obstacles',
  ghost: 'Ghost', path: 'Path + tube', grips: 'Grips', lidar: 'LiDAR', map: 'Map', places: 'Places',
}
export const LAYER_TIP: Record<LayerId, string> = {
  robot: 'The robot, posed from its live joints (30 Hz)', frustum: 'The head camera: its view cone and its live image',
  depth: 'The head depth as points, live (5 Hz, 320x200): unprojected here on the GPU', lookpts: "The look's own depth (640x400, the frame the eyes used)",
  fitted: "The shapes the eyes fitted to each item's points", std: "How sure the eyes are of each item's place (2σ of pose_std: position, yaw)",
  twin: 'The scene the rehearsal ran in (the pick record\'s twin: table, bin, items)', obst: "The rehearsal gate's obstacles (boxes from depth)",
  ghost: 'The rehearsal, replayed as a ghost arm over the live one', path: 'The planned flange path and the tracking tube around it (the reach of ±tube rad)',
  grips: 'Grip candidates: held (green), tried and failed (orange), dropped by the planner (grey)', lidar: 'Both chassis LiDARs (5 Hz), the robot\'s own body filtered out',
  map: 'Map (navigation: later)', places: 'Named places (navigation: later)',
}
const DEFAULT_ON: LayerId[] = ['robot', 'frustum', 'depth', 'fitted', 'std', 'ghost', 'path', 'grips']
const pref = <T,>(k: string, d: T): T => { try { const v = localStorage.getItem('v3:' + k); return v === null ? d : JSON.parse(v) } catch { return d } }
const keep = (k: string, v: unknown) => { try { localStorage.setItem('v3:' + k, JSON.stringify(v)) } catch { /* private window */ } }

export interface LookData { stamp: string; depth: Depth | null; labels: Labels | null; color: ImageBitmap | null; colorUrl: string }
export interface ArmSample { t: number; tube: number | null; tubeR: number | null; speed: number | null; cap: number | null; lead: number | null }

export interface V3State {
  rig: Rig | null; world: World | null; worldUp: boolean
  look: LookMeta | null; lookData: LookData | null; lookErr: string | null
  traj: TrajFile | null; trajName: string | null
  layers: Record<LayerId, boolean>; colour: ColourMode
  stage: StageId | null; focusItem: string | null
  strip: boolean
  hist: ArmSample[]
  pageView: { on: LayerId[]; off?: LayerId[] } | null  // a page's own layers (Navigation: LiDAR + places), under a picked stage's
  liveVer: number  // the live projection's result changed (next/liveproj.ts)
  replayAt: number | null  // replay: the scrubber's time (epoch s, the robot's wall clock); null: live
}
const init3: V3State = {
  rig: null, world: null, worldUp: false, look: null, lookData: null, lookErr: null, traj: null, trajName: null,
  layers: Object.fromEntries(LAYERS.map(l => [l, pref<LayerId[]>('layers', DEFAULT_ON).includes(l)])) as Record<LayerId, boolean>,
  colour: pref<ColourMode>('colour', 'items'), stage: null, focusItem: null, strip: pref('strip', true), hist: [],
  replayAt: null, liveVer: 0, pageView: null,
}
useStore.setState(init3 as unknown as Partial<State>)
export type All = State & V3State
export const use3 = useStore as unknown as UseBoundStore<StoreApi<All>>
export const set3 = (p: Partial<V3State>) => useStore.setState(p as unknown as Partial<State>)
export const get3 = () => useStore.getState() as unknown as All

export function toggleLayer(l: LayerId, on?: boolean) {
  const layers = { ...get3().layers, [l]: on ?? !get3().layers[l] }
  set3({ layers }); keep('layers', LAYERS.filter(k => layers[k]))
}
export function setColour(c: ColourMode) { set3({ colour: c }); keep('colour', c) }
export function setStrip(on: boolean) { set3({ strip: on }); keep('strip', on) }

/* ---- the rig, once */
export async function loadRig() {
  try { set3({ rig: await (await fetch('/v3/rig')).json() }) } catch { setTimeout(loadRig, 2000) }
}

/* ---- the world on /v3/ws: subscribed only while the tab is visible (a hidden tab costs the Thor nothing) */
let ws: WebSocket | null = null
function subscribe() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return
  ws.send(JSON.stringify({ sub: document.visibilityState === 'visible' ? ['world'] : [] }))
}
export function connectWorld() {
  const s = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/v3/ws')
  ws = s
  s.onopen = () => { set3({ worldUp: true }); subscribe() }
  s.onclose = () => { set3({ worldUp: false }); ws = null; setTimeout(connectWorld, 1500) }
  s.onmessage = e => { const m = JSON.parse(e.data); if (m.t === 'world') onWorld(m as World) }
}
document.addEventListener('visibilitychange', subscribe)

export function onWorld(w: World) {  // (replay: the scrubber hands it the world as it stood then)
  const prev = get3().world
  set3({ world: w })
  if (w.look && (w.look.stamp !== get3().look?.stamp || w.look.mtime !== prev?.look?.mtime)) loadLook(w.look.stamp)
  const tn = w.pick?.traj || null
  if (tn !== get3().trajName) loadTraj(tn)
}

/* ---- a look: its data once (a look never changes; the console keeps the encoded files) */
export async function loadLook(stamp: string) {
  try {
    const meta: LookMeta = await (await fetch('/v3/look/' + stamp)).json()
    set3({ look: meta, lookErr: null })
    const [dz, lz, col] = await Promise.all([
      meta.files.depth ? fetch(`/v3/look/${stamp}/depth.rz`).then(r => r.ok ? r.arrayBuffer() : null) : null,
      meta.files.masks ? fetch(`/v3/look/${stamp}/labels.rz`).then(r => r.ok ? r.arrayBuffer() : null) : null,
      meta.files.color ? fetch(`/v3/look/${stamp}/color.jpg`).then(r => r.ok ? r.blob() : null) : null,
    ])
    const [depth, labels, color] = await Promise.all([dz ? decodeRZ16(dz) : null, lz ? decodeRL8(lz) : null, col ? createImageBitmap(col) : null])
    if (get3().look?.stamp !== stamp) return
    set3({ lookData: { stamp, depth, labels, color, colorUrl: `/v3/look/${stamp}/color.jpg` } })
  } catch (e) { set3({ lookErr: String(e) }) }
}
async function loadTraj(name: string | null) {
  set3({ trajName: name, traj: null })
  if (!name) return
  try { const t = await (await fetch(runUrl(name))).json(); if (get3().trajName === name) set3({ traj: t }) } catch { /* no ghost */ }
}

/* ---- the arm's recent history (4 Hz from /ws), for the sparklines: the last 2 minutes */
let lastArm: ArmLive | null | undefined
useStore.subscribe(s => {
  if (s.arm === lastArm) return
  lastArm = s.arm
  const a = s.arm, T = a?.tracking
  if (!a || !T) return
  const h = get3().hist.slice(-479)
  h.push({ t: Date.now() / 1000, tube: T.tube_now_mrad ?? null, tubeR: T.tube_rad != null ? T.tube_rad * 1000 : null, speed: T.moving ? T.speed_now_rad_s ?? 0 : 0,
    cap: a.speed?.cap_rad_s ?? null, lead: a.lookahead?.lead_now_mrad ?? null })
  set3({ hist: h })
})
export const mainState = getMain
