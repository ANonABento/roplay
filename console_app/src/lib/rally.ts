/* The Rally layout (plan console_redesign_1213 f1, M11; user Q38/39: a task layout in Live, stages started by script):
   a ping-pong stage's live status as the page holds it (console/rallydesk.py, rally_status.py), and the views' maths.
   Pure (rally.test.ts). Read only: nothing here starts or steers a stage; STOP / PAUSE / the dead-man act on it through
   the gate as on any motion.

   The table frame (roplay.rally.geometry): origin at the table's centre, +x from the robot toward the person, +y the
   robot's left, +z up, metres. Drawn from above with +x up (the robot at the bottom, as the nav map's "ahead is up"),
   and from the robot's right side with +x to the right. */

/* the table (roplay.rally.ballistics TABLE_X / TABLE_Y / NET_H: half length, half width, net height) */
export const TABLE_HALF_X = 1.37, TABLE_HALF_Y = 0.7625, NET_H = 0.1525
export const VIEW_MARGIN_X = 0.45  // m shown behind each end line (the paddle holds ~0.2 m behind the robot's)
export const VIEW_MARGIN_Y = 0.25
export const SIDE_Z_MIN = -0.1, SIDE_Z_MAX = 0.8  // m over the table top shown in the side view
export const PERSON_STOP_M = 1.1  // the person stop: a point within this of the shoulder (the runbook's ground rules)

export type Pt3 = [number, number, number]
export interface Line { value: unknown; need: string; ok: boolean }
/** A run's balls as a player counts them (rally_status.tally, from the run's summary.json `points`). */
export interface Tally { balls: number; returns: number; best: number; streak: number; last_miss: string | null }
export interface RallyRun { name: string; stage: string; at: number; pass: boolean; n: number; failed: string[]; title?: string | null; tally?: Tally | null }
/** The live count, when the stage publishes it (rally_status doc: asked of the rally side, polish 12-14 #8). */
export interface Score { rally_hits?: number; best_rally?: number; returns?: number; balls?: number; last_miss?: string | null }
/** The {"t": "rally"} message: the stage's status (when one publishes) + the newest runs. */
export interface RallyMsg {
  live: boolean; age_s: number | null; runs: RallyRun[]; stages: Record<string, string>
  stage?: string; run?: string; script?: string; t0?: number; at?: number
  state?: 'running' | 'holding' | 'point' | 'done' | 'aborted' | string; step?: string
  ball?: { track?: [number, number, number, number][]; pred?: Pt3[]; seen_age_s?: number | null }
  stroke?: { plan?: Pt3[]; zone?: string; kind?: string }
  paddle?: { p?: Pt3; table_clear_m?: number | null; table_dist_m?: number | null; net_clear_m?: number | null }
  person?: { near_m?: number | null; stop?: boolean; sources?: Record<string, number | null>; silent_s?: number }
  lines?: Record<string, Line>
  refused?: { at: number; why: string }[]
  title?: string; score?: Score
}

/** The stage's name on the page: its own title when it sends one, else its id as is. Nothing here knows a stage by
 *  name (the runbook's descriptions are a tooltip only): a new stage shows as itself. */
export function stageTitle(r: Pick<RallyMsg, 'stage' | 'title' | 'stages'> | null): { title: string; hint: string } {
  if (!r?.stage) return { title: 'no stage', hint: '' }
  return { title: r.title || r.stage, hint: r.stages?.[r.stage] || '' }
}

/* ---- the counts a player cares about (polish 12-14 #8): this rally's robot hits, the best rally, returns / balls this
   session, the last miss and why. From the live stage's `score` when it publishes one, else the runs' summaries. A
   count nobody reports is null with why (the page shows "—"), never 0. */
export const SCORE_SOURCE_WHY = 'the stage does not publish a live score yet (asked of the rally side): from the finished runs'
export interface RallyScore {
  rally: number | null; rallyWhy: string; best: number | null; returns: number | null; balls: number | null
  lastMiss: string | null; source: string; runs: number
}
const sameDay = (a: number, b: number) => new Date(a * 1000).toDateString() === new Date(b * 1000).toDateString()
export function rallyScore(r: RallyMsg | null, now: number): RallyScore {
  const today = (r?.runs || []).filter(x => sameDay(x.at, now) && x.tally)
  const newest = today[0]?.tally || null
  const sc = r?.live && r.score && r.score.rally_hits != null ? r.score : null
  const add = sc && !today.some(x => x.name === r!.run) ? sc : null  // (a finished run is in the list: not counted twice)
  const total = (f: (t: Tally) => number, live?: number) => !today.length && live == null ? null : today.reduce((n, x) => n + f(x.tally!), 0) + (live ?? 0)
  const bests = today.map(x => x.tally!.best).concat(sc?.best_rally != null ? [sc.best_rally] : [])
  return {
    rally: sc ? sc.rally_hits! : r?.live ? null : newest ? newest.streak : null,
    rallyWhy: sc ? 'live, from the stage' : r?.live ? SCORE_SOURCE_WHY : newest ? "the last run's last rally" : 'no run with balls today',
    best: bests.length ? Math.max(...bests) : null,
    returns: total(t => t.returns, add?.returns), balls: total(t => t.balls, add?.balls),
    lastMiss: sc?.last_miss ?? newest?.last_miss ?? null,
    source: (sc ? 'the live stage' + (today.length ? ' + ' : '') : '') + (today.length ? `today's runs (${today.length})` : sc ? '' : 'no run with balls today'),
    runs: today.length,
  }
}

/** The stage in one word, with its level (ISA-101: grey normal, amber holding / old data, red a failure). */
export function rallyState(r: RallyMsg | null): { word: string; level: 'ok' | 'warn' | 'bad' | 'off'; why: string } {
  if (!r) return { word: 'not heard', level: 'off', why: 'the console has not sent the rally state yet' }
  if (r.live) {
    if (r.state === 'aborted') return { word: 'aborted', level: 'bad', why: r.step || 'the stage stopped early' }
    if (r.state === 'holding' || r.person?.stop) return { word: 'holding', level: 'warn', why: r.step || 'the arm holds' }
    return { word: r.state || 'running', level: 'ok', why: r.step || '' }
  }
  if (r.at && r.age_s != null && r.age_s < 60 && r.state !== 'done') return { word: 'no data', level: 'warn', why: `the stage stopped publishing ${r.age_s.toFixed(0)} s ago` }
  const last = r.runs?.[0]
  return { word: 'no stage', level: 'off', why: last ? `last: ${last.stage} ${last.pass ? 'PASSED' : 'NOT PASSED'}` : 'no stage has run here yet' }
}

/** A stage's pass lines in the runbook's order, failed ones flagged; `need` kept (the operator reads what was needed). */
export function lineRows(lines: Record<string, Line> | undefined): { k: string; v: string; need: string; ok: boolean }[] {
  return Object.entries(lines || {}).filter(([k]) => !k.startsWith('_')).map(([k, l]) => ({ k, v: fmtVal(l.value), need: String(l.need ?? ''), ok: !!l.ok }))
}
export function fmtVal(v: unknown): string {
  if (v == null) return '—'
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3)
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

/** The person watch: the nearest point, each source's age, and which source is silent past the stop threshold. */
export function personView(p: RallyMsg['person']): { text: string; level: 'ok' | 'warn' | 'bad'; silent: string[] } {
  if (!p) return { text: 'no person watch in this stage', level: 'warn', silent: [] }
  const lim = p.silent_s ?? 0.5
  const silent = Object.entries(p.sources || {}).filter(([, a]) => a == null || a > lim).map(([k]) => k)
  const near = p.near_m == null ? 'nobody seen' : `nearest ${p.near_m.toFixed(2)} m`
  if (p.stop) return { text: `${near}: within ${PERSON_STOP_M} m, the arm holds`, level: 'bad', silent }
  if (silent.length) return { text: `${near}; silent: ${silent.join(', ')} (a stop)`, level: 'bad', silent }
  return { text: near, level: 'ok', silent }
}

/* ---- the views */
export interface Fit { s: number; ox: number; oy: number }
/** From above: x (toward the person) up, y left. The whole table plus margins in W x H. */
export function fitTop(W: number, H: number, pad: number): Fit {
  const spanX = 2 * (TABLE_HALF_X + VIEW_MARGIN_X), spanY = 2 * (TABLE_HALF_Y + VIEW_MARGIN_Y)
  const s = Math.min((W - 2 * pad) / spanY, (H - 2 * pad) / spanX)
  return { s, ox: W / 2, oy: H / 2 }
}
export const topPx = (f: Fit, x: number, y: number): [number, number] => [f.ox - y * f.s, f.oy - x * f.s]
/** From the robot's right side: x to the right, z up; the table top at z = 0. */
export function fitSide(W: number, H: number, pad: number): Fit & { z0: number } {
  const spanX = 2 * (TABLE_HALF_X + VIEW_MARGIN_X), spanZ = SIDE_Z_MAX - SIDE_Z_MIN
  const s = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanZ)
  return { s, ox: W / 2, oy: H - pad + SIDE_Z_MIN * s, z0: 0 }
}
export const sidePx = (f: Fit, x: number, z: number): [number, number] => [f.ox + x * f.s, f.oy - z * f.s]

/** The track's newest flight only: points after the last gap longer than `gap` s (the track spans several points). */
export function lastFlight(track: [number, number, number, number][] | undefined, gap = 0.4): [number, number, number, number][] {
  if (!track?.length) return []
  let i = track.length - 1
  while (i > 0 && track[i][0] - track[i - 1][0] <= gap) i--
  return track.slice(i)
}
