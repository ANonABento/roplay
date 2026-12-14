/* The skill viewer's arithmetic, no DOM: the one skill list's filters, the run spec from the page's settings, "is the
   saved tape what these settings would play", speed at one joint speed (the rule from the profile's points, what
   limits it), the preview at a speed not rehearsed yet, the outcome in one line, frame lookup for playback. Tested in
   bench.test.ts. */
import type { Entry, Frames, Obstacle, Rate, Result, RunSpec, Scenes, SkillDetail, SpeedInfo, SpeedScale } from './api'

/* ---- the list -------------------------------------------------------------------------------------------------- */
export type Chip = 'all' | 'planned' | 'learned' | 'gesture' | 'other'
export const CHIPS: [Chip, string, string][] = [
  ['all', 'All', 'Every skill'],
  ['planned', 'Planned', 'Actions whose motion code plans for the scene (a goal, a checked outcome)'],
  ['learned', 'Learned', 'Actions a trained policy does (a goal, a checked outcome)'],
  ['gesture', 'Gestures', 'A recorded motion with no goal: it plays, shrinks to fit, or is refused'],
  ['other', 'Other', 'The brain\'s own tools that are not actions or gestures (say, order, fetch, ...)'],
]
export function chipOf(e: Pick<Entry, 'kind' | 'how'>): Chip {
  return e.kind === 'gesture' ? 'gesture' : e.kind === 'action' ? (e.how === 'learned' ? 'learned' : 'planned') : 'other'
}
/** The entries a chip and a typed filter keep (every word, anywhere in the name, summary or tool). */
export function filterEntries(es: Entry[], chip: Chip, query: string): Entry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  return es.filter(e => (chip === 'all' || chipOf(e) === chip)
    && words.every(w => [e.name, e.summary, e.tool, e.implements].join(' ').toLowerCase().includes(w)))
}
export const chipCount = (es: Entry[], chip: Chip) => chip === 'all' ? es.length : es.filter(e => chipOf(e) === chip).length

/* ---- the settings and the run they ask for ------------------------------------------------------------------- */
export type Space = 'empty' | 'around'
/** Where a gesture starts: as it was made (the tape's reference pose), or where the robot is (its live joints, taken
 *  once when chosen and again on "take again": the rehearsal Play on robot needs). */
export type Start = 'made' | 'robot'
export interface Settings { space: Space; speed: number | null; params: Record<string, number>; obstacles: Obstacle[]
  start?: Start; joints?: Record<string, number> | null }
export const START_DIGITS = 4  // decimals of a live joint angle in the spec (0.1 mrad: under the feed's noise, far under the start tolerance)
/** The live joints, as a start: the arm, torso and head joints, rounded. */
export function liveJoints(names: string[] | null, q: number[] | null): Record<string, number> | null {
  if (!names || !q) return null
  const out: Record<string, number> = {}
  names.forEach((n, i) => { if (/_(arm|body|head)_/.test(n) && isFinite(q[i])) out[n] = +q[i].toFixed(START_DIGITS) })
  return Object.keys(out).length ? out : null
}
export const SPACES: Record<'gesture' | 'action', [Space, string, string][]> = {
  gesture: [['empty', 'Empty', 'Nothing in reach: the gesture as it was made'], ['around', 'Around the robot', 'What the robot saw at its latest look']],
  action: [['empty', 'Demo table', 'The demo table and its items (an action needs a table and an item)'], ['around', 'Around the robot', 'What the robot saw at its latest look']],
}
/** The detected space: the newest eyes look (the bench's catalog lists them newest first). */
export const latestLook = (sc: Scenes) => sc.looks.find(l => !l.error) || null

/** The settings a skill starts with: the empty space, the speed its tape was saved at (else the robot's cap), the
 *  declared defaults, no obstacles: for a gesture, exactly its saved tape. */
export function defaults(skill: SkillDetail, scale: SpeedScale): Settings {
  return { space: 'empty', speed: skill.kind === 'gesture' ? skill.speed_info?.saved_speed_rad_s ?? scale.robot : null,
    params: Object.fromEntries(Object.entries(skill.params || {}).map(([k, d]) => [k, d.default])), obstacles: [], start: 'made', joints: null }
}

/** What the robot uses now (plan M6, user Q24): the settings a skill starts with on the Skills page. The space the robot
 *  rehearses in (its latest look, else the empty space: the bench has no measured counter), the speed it runs at in the
 *  console's speed setting now (`scale.robot`), from where it stands (its live joints, taken once; until the feed has
 *  them, taken when they arrive), the declared defaults, no boxes. */
export function robotDefaults(skill: SkillDetail, scale: SpeedScale, sc: Scenes, live: Record<string, number> | null): Settings {
  const g = skill.kind === 'gesture'
  return { space: latestLook(sc) ? 'around' : 'empty', speed: g ? scale.robot : null,
    params: Object.fromEntries(Object.entries(skill.params || {}).map(([k, d]) => [k, d.default])), obstacles: [],
    start: g ? 'robot' : 'made', joints: g ? live : null }
}
/** How these settings differ from what the robot uses now ([] = they are what it uses): each a few words. The joints'
 *  own values are not compared (a new reading is the same choice). */
export function customOf(s: Settings, robot: Settings): string[] {
  const out: string[] = []
  if (s.space !== robot.space) out.push(`space: ${s.space === 'around' ? 'around the robot' : 'empty'}`)
  if (robot.speed != null && (s.speed == null || Math.abs(s.speed - robot.speed) > SPEED_SAME)) out.push(`speed ${fmt(s.speed, 2)} (robot ${fmt(robot.speed, 2)})`)
  if ((s.start || 'made') !== (robot.start || 'made')) out.push(s.start === 'robot' ? 'start: where the robot is' : 'start: as made')
  if (Object.entries(robot.params).some(([k, v]) => Math.abs((s.params[k] ?? v) - v) > PARAM_SAME)) out.push('parameters')
  if (s.obstacles.length) out.push(`${s.obstacles.length} box${s.obstacles.length > 1 ? 'es' : ''}`)
  return out
}

/* ---- the status matrix (plan M6): per skill x use, from the server's /bench/status -------------------------------- */
export interface RehearsalRow { id: string; verdict: string | null; ran: boolean; ended: number | null; name?: string | null; speed_rad_s: number | null
  speed_class?: string | null; from_here: boolean; scene?: string; manifest_same: boolean }
export interface PlayRow { ok: boolean; why: string; at: number; speed_mode?: string; key?: string }
export interface BenchStatus { skills: Record<string, { rehearsal?: RehearsalRow }>; plays: Record<string, PlayRow>; now: number; max_age_s: number }
export type Cell = { level: 'ok' | 'warn' | 'bad' | 'none'; text: string; title: string }
const ago = (s: number) => s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`
/** The robot column: the newest finished rehearsal of this skill, its verdict apart from its freshness. */
export function robotCell(r: RehearsalRow | undefined, now: number, maxAge: number): Cell {
  if (!r) return { level: 'none', text: '—', title: 'not rehearsed (since the console\'s data folder began)' }
  const age = now - (r.ended || 0), pass = r.verdict === 'pass' && r.ran
  const fresh = age <= maxAge && r.manifest_same && r.from_here
  const why = !r.manifest_same ? 'its manifest changed since' : !r.from_here ? 'from a made-up start pose, not where the robot stood' : age > maxAge ? `older than ${Math.round(maxAge / 60)} min: Play rehearses again` : 'fresh'
  return { level: !pass ? 'bad' : fresh ? 'ok' : 'warn', text: `${pass ? 'passed' : r.verdict || 'failed'} · ${ago(age)}`,
    title: `${pass ? 'Passed' : 'Did not pass'} at ${fmt(r.speed_rad_s, 2)} rad/s, ${ago(age)}; ${why}` }
}
export function playCell(p: PlayRow | undefined, now: number): Cell {
  if (!p) return { level: 'none', text: '—', title: 'never played on the robot from this console' }
  return { level: p.ok ? 'ok' : 'warn', text: `${p.ok ? 'played' : 'not played'} · ${ago(now - p.at)}`, title: `${p.why}${p.speed_mode ? ` (at ${p.speed_mode} speed)` : ''}` }
}

/** The run spec of these settings (roplay/factory/bench/spec.py RunSpec), with the server's defaults filled in. */
export function specOf(skill: SkillDetail, sc: Scenes, s: Settings): RunSpec | null {
  const g = skill.kind === 'gesture', look = latestLook(sc)
  if (s.space === 'around' && !look) return null
  const scene = s.space === 'around' ? 'detected' : g ? sc.empty : sc.action[0]?.id || 'demo'
  const live = g && s.start === 'robot' && s.joints ? s.joints : null
  return normSpec({ skill: skill.id, scene, look: s.space === 'around' ? look!.stamp : null, start: live ? 'robot' : null, seed: 0,
    item: null, speed_class: 'near', speed_rad_s: g ? s.speed : null, time_scale: null, params: s.params, obstacles: s.obstacles,
    joints: live })
}

/** Is the skill's saved tape exactly what these settings play (no twin needed to watch it)? */
export function isSavedTape(skill: SkillDetail, s: Settings): boolean {
  const saved = skill.speed_info?.saved_speed_rad_s
  return skill.kind === 'gesture' && s.space === 'empty' && s.start !== 'robot' && !s.obstacles.length && saved != null && s.speed != null
    && Math.abs(s.speed - saved) < SPEED_SAME && Object.entries(skill.params || {}).every(([k, d]) => Math.abs((s.params[k] ?? d.default) - d.default) < PARAM_SAME)
}
const SPEED_SAME = 1e-6, PARAM_SAME = 1e-9

/* ---- speed at one joint speed ------------------------------------------------------------------------------ */
export type LimitName = 'speed' | 'acc' | 'link'
export const LIMIT_WORDS: Record<LimitName | 'none', string> = { speed: 'joint speed', acc: 'acceleration', link: 'hand speed', none: 'nothing' }

/** Linear through the points, held flat past either end; null where a point it needs has none (speeds._interp). */
function interp(v: number, xs: number[], ys: (number | null)[]): number | null {
  const k = ys.findIndex(y => y == null)
  if (k === 0) return null
  if (k > 0) { if (v >= xs[k] - 1e-12) return null; xs = xs.slice(0, k); ys = ys.slice(0, k) }
  if (v <= xs[0]) return ys[0]
  for (let i = 1; i < xs.length; i++) if (v <= xs[i]) return ys[i - 1]! + (ys[i]! - ys[i - 1]!) * (v - xs[i - 1]) / (xs[i] - xs[i - 1])
  return ys[ys.length - 1]
}
/** Acceleration (rad/s²) and hand-speed limit (m/s) at joint speed v, by the profile's rule (speeds.limits_at). */
export function limitsAt(scale: SpeedScale, v: number): { acc: number | null; link: number | null } {
  const xs = scale.points.map(p => p.v)
  return { acc: interp(v, xs, scale.points.map(p => p.acc)), link: interp(v, xs, scale.points.map(p => p.link)) }
}
/** What a gesture's tape is limited by at joint speed v (as fast as v allows), how many times slower than its saved
 *  timing it then plays (`factor`, f: run.py retimed's) and how long its played part takes: every speed / f, every
 *  acceleration / f² for a tape played f times slower (roplay/factory/bench/run.py retimed). */
export function limitedBy(info: SpeedInfo, scale: SpeedScale, v: number): { binds: LimitName | 'none'; factor: number; duration_s: number } {
  const lim = limitsAt(scale, v), p = info.peaks
  const vel = info.joints.map(j => Math.min(v * scale.margin, info.track_limit_rad_s?.[j] ?? Infinity))
  const asks: Record<LimitName, number> = {
    speed: Math.max(0, ...p.vel.map((x, i) => x / vel[i])),
    acc: lim.acc ? Math.sqrt(p.acc / lim.acc) : 0,
    link: lim.link && p.link != null ? p.link / (scale.link_share * lim.link) : 0,
  }
  let binds: LimitName | 'none' = 'none', f = 0
  for (const k of ['speed', 'acc', 'link'] as LimitName[]) if (asks[k] > f) { f = asks[k]; binds = k }
  return { binds, factor: f, duration_s: info.duration_s * f }
}
export const onRobot = (scale: SpeedScale, v: number | null) => v != null && v <= scale.robot + 1e-9

/* ---- the preview: what the view shows before a rehearsal at the chosen speed exists ---------------------------- */
/** Frames timed at `from` times the saved tape's timing, retimed to `to` times it: every time × to / from (the path
 *  kept, its clock stretched evenly, as run.py retimed re-times a tape). A preview only: a twin run at that speed
 *  plans its own ways in and out and says what the robot may play. */
export function retimeFrames<F extends Pick<Frames, 'time'>>(f: F, from: number, to: number): F {
  const k = from > 0 && to > 0 ? to / from : 1
  return k === 1 ? f : { ...f, time: f.time.map(t => t * k) }
}
/** Two run specs alike in everything but the speed (a rehearsal of these settings at another speed). */
export function sameButSpeed(a: RunSpec | null | undefined, b: RunSpec | null | undefined): boolean {
  return !!a && !!b && sameSpec({ ...a, speed_rad_s: null }, { ...b, speed_rad_s: null })
}

/* ---- the outcome in one line ------------------------------------------------------------------------------------ */
const PART_WORDS: [RegExp, string][] = [[/^gripper_r/, 'the right hand'], [/^gripper_l/, 'the left hand'], [/^arm_r/, 'the right arm'],
  [/^arm_l/, 'the left arm'], [/^head/, 'the head'], [/^body|^chassis|^base_link/, 'the body']]
const OBSTACLE = /^(?:obstacle_)?bench_(.+)$/
/** A twin body in words: the robot's part ("the right hand"), an added box by its name ("box_1"), else the name. */
export function bodyWords(name: string): string {
  const box = OBSTACLE.exec(name)
  if (box) return box[1]
  return PART_WORDS.find(([re]) => re.test(name))?.[1] || name.replace(/^obstacle_/, '').replace(/_/g, ' ')
}
/** "a|b" as "b at the right arm": the robot's part last, whatever the order. */
export function pairWords(pair: string | null | undefined): string {
  const [a, b] = pairNames(pair)
  if (!a) return ''
  if (!b) return bodyWords(a)
  const robotA = PART_WORDS.some(([re]) => re.test(a))
  return robotA ? `${bodyWords(b)} at ${bodyWords(a)}` : `${bodyWords(a)} at ${bodyWords(b)}`
}
export type Tone = 'ok' | 'warn' | 'bad'
/** The run's outcome as one line and a tone: "fine", "plays at 79 % size", "refused: box_1 at the right arm". */
export function outcomeLine(r: Result): [Tone, string] {
  if (r.unsafe?.length) return ['bad', `failed: ${r.unsafe[0]}`]
  if (r.verdict === 'refused') {
    const what = pairWords(r.cause?.pair) || (r.cause?.hit ? pairWords(r.cause.hit) : '') || r.why_not || r.cause?.say || r.say
    return ['warn', `refused: ${what}`]
  }
  if (r.verdict !== 'pass') return ['bad', `${r.verdict}: ${r.why_not || r.say}`]
  if (r.kind === 'gesture' && r.scale != null && r.scale < 1 - 1e-9) return ['warn', `plays at ${Math.round(r.scale * 100)} % size`]
  return ['ok', 'fine']
}

/* ---- runs, frames, boxes ----------------------------------------------------------------------------------------- */
/** "6/6 · 4/6": the gate's rates in the twin as the register stage wrote them; '' when none. */
export const rateText = (rates: Rate[] | null | undefined) => (rates || []).filter(r => r.n != null).map(r => `${r.successes}/${r.n}`).join(' · ')
export const shortVersion = (v: string | null | undefined) => (v || '').split('+')[0].slice(0, 10)

/** The frame at or before time t (binary search), and how far to the next one (0..1). */
export function frameAt(f: Pick<Frames, 'time'>, t: number): [number, number] {
  const T = f.time, n = T.length
  if (!n || t <= T[0]) return [0, 0]
  if (t >= T[n - 1]) return [n - 1, 0]
  let lo = 0, hi = n - 1
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid }
  return [lo, (t - T[lo]) / Math.max(1e-9, T[hi] - T[lo])]
}
export function lerpRow(a: number[], b: number[], u: number): number[] { return a.map((x, i) => x + (b[i] - x) * u) }

/** One key per run: every setting (keys in any order). */
export function specKey(s: RunSpec | null | undefined): string { return s ? canon(s) : '' }
export function sameSpec(a: RunSpec | null | undefined, b: RunSpec | null | undefined): boolean { return !!a && !!b && canon(a) === canon(b) }
function canon(x: unknown): string {
  if (Array.isArray(x)) return '[' + x.map(canon).join(',') + ']'
  if (x && typeof x === 'object') return '{' + Object.keys(x).sort().filter(k => (x as Record<string, unknown>)[k] !== undefined)
    .map(k => JSON.stringify(k) + ':' + canon((x as Record<string, unknown>)[k])).join(',') + '}'
  return JSON.stringify(x ?? null)
}

/** The spec as the server keeps it (its defaults filled in), so "same as the run" compares like with like. */
export function normSpec(s: RunSpec): RunSpec {
  return { skill: s.skill, scene: s.scene, look: s.look ?? null, start: s.start ?? null, seed: s.seed ?? 0, item: s.item ?? null,
    speed_class: s.speed_class || 'near', speed_rad_s: s.speed_rad_s ?? null, time_scale: s.time_scale ?? null, params: { ...s.params },
    obstacles: s.obstacles.map(o => ({ name: o.name, x: o.x, y: o.y, z: o.z, size: [...o.size] as [number, number, number] })),
    joints: s.joints ? { ...s.joints } : null }
}

/** A new box's name: the first free "box_<n>" / "pillar_<n>". */
export function freeName(obs: Obstacle[], stem: string): string {
  for (let k = 1; ; k++) if (!obs.some(o => o.name === `${stem}_${k}`)) return `${stem}_${k}`
}

/** The body names in a "a|b" pair (a clearance, a contact, what a refusal was about). */
export function pairNames(pair: string | undefined | null): string[] { return (pair || '').split('|').map(s => s.trim()).filter(Boolean) }
/** The person's boxes among body names: the twin calls an added box obstacle_bench_<name> (spec.py OBSTACLE_PREFIX). */
export function boxNames(bodies: string[]): string[] { return bodies.map(b => OBSTACLE.exec(b)?.[1]).filter((x): x is string => !!x) }

export const fmt = (x: number | null | undefined, d = 2) => x == null || !isFinite(x) ? '—' : x.toFixed(d)
export const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))
