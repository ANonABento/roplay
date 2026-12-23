/* Places and the nav task (plan console_redesign_1213 f4, M10): the nav lane's status as the page holds it, the map's
   maths (the venue frame <-> canvas pixels), and the page's own reading of what a hold-to-go would be refused for.
   Pure: no DOM (tested in navmap.test.ts). The server decides (console/navdesk.py go_block); the page only shows why
   first, so a hold that can't go is greyed with its reason instead of sending a command that will be refused.

   The map frame is the venue's: origin at the booth's centre, +x toward the customer, +y to the robot's left, metres,
   yaw in rad. Drawn with +x up and +y left (as the LiDAR minimap: ahead is up). */
import type { Gate } from './store'

export type Pose = [number, number, number]
export interface NavPlace {
  name: string; pose: Pose; kind: 'station' | 'taught' | 'table' | string; aliases?: string[]
  // nav4 (the arrive step adds them; read tolerantly: any of these names, a [x, y, yaw] or {x, y, yaw}): where the
  // vendor's planner stops (a stand-off with clearance from the furniture) and where our dock finishes (the stance)
  standoff?: unknown; stand_off?: unknown; approach?: unknown; final?: unknown; dock?: unknown
}
export interface NavLast { job: string; status: string; why: string; at: number; secs?: number }
/** The {"t": "nav"} message (navdesk.view): the lane's status when it runs, else the places on disk. */
export interface NavMsg {
  live: boolean; age_s: number | null; map_id?: string; driver?: string
  pose?: Pose; speed?: number | null; lim?: { vx: number; wz: number } | null
  job?: string | null; since?: number | null; target?: { name: string; pose: Pose } | null; start_dist?: number | null
  last?: NavLast | null; can_follow?: boolean; places: NavPlace[]
  setting?: string; session_scenario?: string | null; session_arm?: string | null
  landmarks?: NavLandmark[]; items?: NavItem[]
}
/** A place the robot suggests from what it saw (navigation 3, landmarks.py LandmarkStore): never a drive target until
    accepted. Its footprint (x, y, yaw, depth along yaw, length), the spot it would stand at, the looks for / against. */
export interface NavLandmark {
  id: string; label: string; name: string; status: 'suggested' | 'accepted' | 'rejected' | string
  x: number; y: number; yaw: number; depth: number; length: number; stand: Pose; hits: number; misses: number
}
/** Where a thing was last seen (object_memory.py layer): confidence now (it decays), its age, the place by it. */
export interface NavItem { label: string; x: number; y: number; z: number; age_s: number; conf: number; place?: string | null }
export interface NavTable { name: string; pose: Pose; depth: number; length: number; shelf: boolean }
/** GET /nav/map: the venue the places are drawn on. */
export interface NavMap { map_id: string; source: string; size: [number, number]; bounds: [number, number, number, number]; home: Pose; standoff: number; tables: NavTable[]; bin: { pose: Pose; size: [number, number] }; stations: NavPlace[]; error?: string }

export const NAV_DRAW_HZ = 5  // the map redraws at most this often (the lane writes 5 Hz while it moves)
export const NAV_STALE_S = 3  // = nav_link.FRESH_S: an older status is NoData (no lane)
export const MAP_PAD_PX = 18  // canvas margin around the venue
export const AIM_MIN_M = 0.08  // a drag shorter than this sets no heading (a click)
export const TRAIL_MAX = 600  // robot positions kept for the trail (~2 min at 5 Hz)
export const TRAIL_STEP_M = 0.02  // a new trail point once the base moved this far
export const PLACE_NAME_MAX = 40  // = nav_link.NAME_MAX
export const NAV_SCENARIOS = ['social']  // = navdesk.NAV_SCENARIOS: the sessions that run the nav lane

/* ---- the map's maths */
export interface View { s: number; cx: number; cy: number; mx: number; my: number }
/** Fit the venue bounds into a W x H canvas (+x up, +y left), `pad` px around. */
export function fit(b: [number, number, number, number], W: number, H: number, pad = MAP_PAD_PX): View {
  const spanX = Math.max(b[2] - b[0], 0.1), spanY = Math.max(b[3] - b[1], 0.1)
  const s = Math.max(0.001, Math.min((W - 2 * pad) / spanY, (H - 2 * pad) / spanX))
  return { s, cx: W / 2, cy: H / 2, mx: (b[0] + b[2]) / 2, my: (b[1] + b[3]) / 2 }
}
export const toPx = (v: View, x: number, y: number): [number, number] => [v.cx - (y - v.my) * v.s, v.cy - (x - v.mx) * v.s]
export const toMap = (v: View, px: number, py: number): [number, number] => [v.mx + (v.cy - py) / v.s, v.my + (v.cx - px) / v.s]
/** A heading on screen: yaw 0 (+x) points up, +yaw turns left (counter-clockwise on screen). Unit vector in px. */
export const yawPx = (yaw: number): [number, number] => [-Math.sin(yaw), -Math.cos(yaw)]
/** The heading from a click point to where the drag went (map frame), or null for a click (shorter than AIM_MIN_M). */
export function aimYaw(from: [number, number], to: [number, number], min = AIM_MIN_M): number | null {
  const dx = to[0] - from[0], dy = to[1] - from[1]
  return Math.hypot(dx, dy) < min ? null : Math.atan2(dy, dx)
}
export const inBounds = (b: [number, number, number, number], x: number, y: number) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
/** A table's top as 4 corners (map frame): depth along its yaw, length across. */
export function rectCorners(p: Pose, depth: number, length: number): [number, number][] {
  const [x, y, a] = p, c = Math.cos(a), s = Math.sin(a), d = depth / 2, l = length / 2
  return [[d, l], [d, -l], [-d, -l], [-d, l]].map(([u, w]) => [x + c * u - s * w, y + s * u + c * w])
}

/* ---- the job */
/** "go_to:shelf" -> "go to shelf"; "follow" -> "follow". */
export const jobLabel = (job: string | null | undefined) => job ? job.replace(/^go_to:/, 'go to ') : 'none'
export interface Progress { dist: number | null; frac: number | null; secs: number | null; speed: number | null }
/** How far the running go_to is: metres left, the share done (from where it began), seconds since. */
export function progress(n: NavMsg | null, nowS: number): Progress | null {
  if (!n || !n.live || !n.job) return null
  const secs = n.since != null ? Math.max(0, nowS - n.since) : null
  if (!n.target || !n.pose) return { dist: null, frac: null, secs, speed: n.speed ?? null }
  const dist = Math.hypot(n.target.pose[0] - n.pose[0], n.target.pose[1] - n.pose[1])
  const frac = n.start_dist && n.start_dist > 0 ? Math.max(0, Math.min(1, 1 - dist / n.start_dist)) : null
  return { dist, frac, secs, speed: n.speed ?? null }
}

/** The lane in one word: live / no data (it stopped writing) / off (with why). */
export function laneState(n: NavMsg | null): { word: string; level: 'ok' | 'warn' | 'off'; why: string } {
  if (!n) return { word: 'not heard', level: 'off', why: 'the console has not sent the nav state yet' }
  if (n.live) return { word: n.job ? jobLabel(n.job) : 'idle', level: 'ok', why: `the session's nav lane (${n.driver || 'twin'} base) is running` }
  if (n.age_s != null && n.age_s < 60) return { word: 'no data', level: 'warn', why: `the nav lane stopped writing ${n.age_s.toFixed(0)} s ago` }
  if (n.setting !== 'on') return { word: 'off', level: 'off', why: 'Navigation is off (Robot → Settings): sessions offer no base tools' }
  return { word: 'no session', level: 'off', why: 'Navigation is on: start a social session (twin arm) to drive the base' }
}

/* ---- why a go / follow would be refused (the server's go_block, for the button's grey and its words) */
export interface GoInput { nav: NavMsg | null; gate: Gate; homing: string | null; linkLost: boolean; place: string | null; follow?: boolean }
export function goBlock(i: GoInput): string | null {
  const n = i.nav
  if (i.linkLost) return 'the link to the robot is lost'
  if (n?.session_arm === 'real') return 'the real robot has no base driver in the session yet (robot-day N3 / N7): use the step pad'
  if (!n?.live) return laneState(n).why
  if (i.homing) return `busy: ${i.homing}`
  if (i.gate === undefined) return 'the gate is not known yet'
  if (i.gate) return i.gate[0] === 'pause' ? 'PAUSED: resume first (hold Space)' : i.gate[0] === 'start' ? 'the session is at START: GO first (hold Space)' : `the gate is ${String(i.gate[0]).toUpperCase()}: RESET, then GO`
  if (i.follow) return n.can_follow ? null : 'follow needs a person tracker, and this session\'s base has none'
  if (i.place == null) return 'pick a place first'
  if (!n.places.some(p => p.name === i.place)) return `no place called '${i.place}' on this map`
  return null
}

/** Why a typed name can't be a new place (null: fine). Stations are the venue's own. */
export function nameBlock(name: string, places: NavPlace[]): string | null {
  const t = tidy(name)
  if (!t) return 'type a name (letters or digits)'
  if (name.length > PLACE_NAME_MAX) return `at most ${PLACE_NAME_MAX} characters`
  const st = places.find(p => p.kind === 'station' && normalise(p.name) === normalise(t))
  if (st) return `'${st.name}' is a venue station (from the venue file)`
  return null
}
/** places.py tidy / normalise, as the server matches names (articles out, lower case, a plural's s off). */
const ARTICLES = new Set(['the', 'a', 'an', 'that', 'this', 'my', 'our'])
export const tidy = (s: string) => s.toLowerCase().replace(/-/g, ' ').replace(/[^a-z0-9 ]+/g, ' ').split(/\s+/).filter(w => w && !ARTICLES.has(w)).join(' ')
export const normalise = (s: string) => tidy(s).split(' ').map(w => w.length > 3 && w.endsWith('s') && !w.endsWith('ss') ? w.slice(0, -1) : w).join(' ')

/** The trail: append the pose when it moved TRAIL_STEP_M, keep TRAIL_MAX. Returns the same array (mutated). */
export function pushTrail(tr: [number, number][], p: Pose | undefined): [number, number][] {
  if (!p) return tr
  const l = tr[tr.length - 1]
  if (!l || Math.hypot(l[0] - p[0], l[1] - p[1]) >= TRAIL_STEP_M) { tr.push([p[0], p[1]]); if (tr.length > TRAIL_MAX) tr.shift() }
  return tr
}

/* ---- navigation 3: suggested places and last-seen items */
export const ITEM_MIN_ALPHA = 0.25  // the faintest an item is drawn (its confidence near the memory's forget level)
/** The suggestions still waiting for an answer, the best supported first. */
export function suggested(nav: NavMsg | null): NavLandmark[] {
  return (nav?.landmarks || []).filter(l => l.status === 'suggested').sort((a, b) => b.hits - a.hits || a.name.localeCompare(b.name))
}
/** How strongly an item is drawn: its confidence, never fainter than ITEM_MIN_ALPHA. */
export const itemAlpha = (conf: number) => Math.max(ITEM_MIN_ALPHA, Math.min(1, conf))
/** "12 s" / "4 min" / "2 h": an item's age as said on the map. */
export function ageWord(s: number): string {
  if (!isFinite(s) || s < 0) return '?'
  return s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${Math.round(s / 3600)} h`
}

/* ---- nav4: a place's stand-off and final spots; poses said with units */
const STANDOFF_KEYS = ['standoff', 'stand_off', 'approach'] as const
const FINAL_KEYS = ['final', 'dock'] as const
export const SAME_SPOT_M = 0.02  // a stand-off this close to the final spot is the same spot (not drawn twice)
/** A pose as the server may send it: [x, y, yaw] or {x, y, yaw}; null when it isn't one. */
export function asPose(v: unknown): Pose | null {
  if (Array.isArray(v) && v.length >= 2 && v.slice(0, 3).every(n => typeof n === 'number' && isFinite(n)))
    return [v[0], v[1], typeof v[2] === 'number' ? v[2] : 0]
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>
    if (typeof o.x === 'number' && typeof o.y === 'number') return [o.x, o.y, typeof o.yaw === 'number' ? o.yaw : 0]
    if ('pose' in o) return asPose(o.pose)
  }
  return null
}
/** {final, standoff}: where the robot ends up (the final spot, else the place's pose) and, when the place has one
    apart from it, the stand-off the vendor's planner drives to first (null: it drives straight to the place). */
export function placeSpots(p: NavPlace): { final: Pose; standoff: Pose | null; gap_m: number | null } {
  const rec = p as unknown as Record<string, unknown>
  const pick = (keys: readonly string[]) => { for (const k of keys) { const q = asPose(rec[k]); if (q) return q } return null }
  const final = pick(FINAL_KEYS) || p.pose
  const st = pick(STANDOFF_KEYS)
  const gap = st ? Math.hypot(st[0] - final[0], st[1] - final[1]) : null
  return gap != null && gap > SAME_SPOT_M ? { final, standoff: st, gap_m: gap } : { final, standoff: null, gap_m: null }
}
const deg = (r: number) => Math.round(r * 180 / Math.PI)
/** "x 1.23 m · y -0.40 m · facing 90°": a pose in plain words with units. */
export const poseWords = (p: Pose) => `x ${p[0].toFixed(2)} m · y ${p[1].toFixed(2)} m · facing ${deg(p[2])}°`
