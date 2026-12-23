/* The skill bench's data (roplay/runtime/g2/console/bench.py over roplay/factory/bench): the registered skills, the
   scenes, one twin run at a time (POST, then read it as it goes), and whether that run may be played on the robot.
   The robot command itself goes on the safety socket (lib/link.ts send), as DRIVE and RESET do. */
export const BENCH = {
  skills: '/bench/skills',
  skill: (id: string) => `/bench/skill/${id.split('/').map(encodeURIComponent).join('/')}`,
  tape: (id: string) => `/bench/tape/${id.split('/').map(encodeURIComponent).join('/')}`,
  runs: '/bench/runs',
  run: (id: string, from = 0) => `/bench/runs/${id}?from=${from}`,
  stop: (id: string) => `/bench/runs/${id}/stop`,
  play: (id: string) => `/bench/play/${id}`,
  status: '/bench/status',
}
export const RUN_POLL_MS = 400    // a running twin run is read again this often (its frames come in as they are made)
export const PLAY_POLL_MS = 1000  // the robot checks (gate, dead-man) are read again this often while a passing run is shown
export const STATUS_POLL_MS = 5000  // the status matrix (rehearsals on disk, last plays): a GET of what the server keeps, no robot read

export interface ParamDecl { min: number; max: number; default: number; step: number | null; unit: string; doc: string }
export interface Rate { successes: number | null; n: number | null; scope: string; by_category: Record<string, [number, number]> }
export interface SkillRow {
  id: string; name: string; source: string; file: string; kind: 'gesture' | 'action' | 'other'; group: string
  summary?: string; version?: string; runnable: boolean; why_not?: string | null; error: string | null
  real_ok?: boolean; safety_mode?: string; job?: string; rates?: Rate[]; verified_note?: string | null
  params?: Record<string, ParamDecl>; param_problems?: string[]; digest?: string
  parts?: string[]; duration_s?: number; time_scale?: number; binding?: string; min_scale?: number; task?: string
  speed?: { class?: string; joint_speed_rad_s?: number; joint_acc_rad_s2?: number; link_speed_m_s?: number }
}
export interface ClassCaps { name: string; vel: number[]; acc: number | number[] | null; link: number | null; refused_above: number; robot: boolean
  where: Record<string, string>; fastest_time_scale: number; binds: string; asks: Record<string, number>; error?: string }
/** `duration_s`: what the skill plays of its tape (its `span`: the main phase, or the whole clip) at the saved timing;
 *  the ways in and out come on top (planned per run). */
export interface SpeedInfo { joints: string[]; peaks: { vel: number[]; acc: number; acc_joint?: number[]; link: number | null }; time_scale: number; duration_s: number
  tape_duration_s?: number; span?: 'main' | 'clip'; tape_class: string; classes: ClassCaps[]; robot_class: string | null
  saved_speed_rad_s: number | null; track_limit_rad_s: Record<string, number> }
/** The speed slider's scale (catalog.speed_scale): every number from the profile and the code. */
export interface SpeedPoint { v: number; from: string; acc: number | null; link: number | null }
/** `robot`: the joint speed the robot runs at in the console's speed setting now (`mode`: near | operator), `near`: the
 *  NEAR cap (measured safe with people near). */
export interface SpeedScale { min: number; max: number; robot: number; points: SpeedPoint[]; margin: number; link_share: number; measured_stops: number[][]
  mode?: string; link_m_s?: number | null; near?: number }
/** One version of a skill (a registry row, entries.py _version). */
export interface Version { id: string; source: string; version: string | null; made: string | null; registered_at: number | null
  saved_speed_rad_s: number | null; speed_class: string | null; rates: Rate[] | null; real_ok: boolean | null; runnable: boolean | null
  error: string | null; duration_s: number | null; group: string | null; params: number }
/** One skill of the one list (roplay/factory/bench/entries.py). */
export interface Entry { id: string; name: string; kind: 'gesture' | 'action' | 'other'; how: 'planned' | 'learned' | null; summary: string
  brain: boolean; tool: string | null; handwritten: boolean; skill: string | null; versions: Version[]; twin: 'tape' | 'run' | null
  why_no_twin: string | null; guards: string[]; safety_mode: string | null; implements: string | null; implemented_by: string[]
  real_ok: boolean; error: string | null; args?: string[] }
/** A gesture's saved tape as frames (catalog.tape): what its skill commands from its reference pose in the empty space
 *  at the saved speed (the way in, the part it plays, the way back; `times` like a run's), no physics. */
export interface Tape { skill: string; file: string; digest: string; names: string[]; q0: number[]; duration_s: number
  rates: Rate[]; saved_speed_rad_s: number | null; frames: Omit<Frames, 'from' | 'n'>; planned?: boolean
  times?: Record<string, number | null> }
export interface SkillDetail extends SkillRow { speed_info?: SpeedInfo }
export interface Look { stamp: string; items?: string[]; obstacles?: number; table?: boolean; joints?: boolean; said?: string; error?: string }
export interface Scenes {
  empty: string; looks: Look[]; default_start: string
  gesture: { id: string; summary: string; starts: string[]; constrained: boolean }[]
  action: { id: string; summary: string; required: boolean }[]
  starts: { id: string; summary: string }[]
}
export interface Catalog { skills: SkillRow[]; entries: Entry[]; scenes: Scenes; speed: SpeedScale; player: boolean }

export interface Obstacle { name: string; x: number; y: number; z: number; size: [number, number, number] }
/** One run (roplay/factory/bench/spec.py RunSpec). */
export interface RunSpec {
  skill: string; scene: string; look?: string | null; start?: string | null; seed: number; item?: string | null
  speed_class: string; speed_rad_s?: number | null; time_scale?: number | null; params: Record<string, number>; obstacles: Obstacle[]
  joints?: Record<string, number> | null  // the start "robot": the robot's joints as the page read them from the live feed
}

export interface Geom { type: 'box' | 'cylinder' | 'sphere' | 'capsule'; size: number[]; pos: number[]; quat: number[]; rgba: number[] }
export interface Body { name: string; movable: boolean; pos: number[]; quat: number[]; geoms: Geom[] }
export interface SceneMsg { bodies: Body[]; names: string[]; q0: number[]; base: number[]; items: { name: string; kind: string }[]
  start: Record<string, unknown> }
export interface Frames { from: number; n: number; time: number[]; q: number[][]; base: number[][]; b: number[][][] }
export interface Limit { cap: number | null; reached: number | null; ratio: number | null }
export interface Timing { class: string | null; speed_rad_s?: number | null; robot_caps: boolean; time_scale?: number; tape_time_scale?: number; fastest_time_scale?: number
  factor?: number  // how many times slower than the saved tape it was played (run.py retimed)
  duration_s?: number; limits?: Record<'speed' | 'acc' | 'link', Limit>; binds?: string; over?: string[]; refused_above_rad_s?: number; note?: string }
export interface Result {
  mode: 'run' | 'scene'; kind: 'gesture' | 'action'; verdict: 'pass' | 'fail' | 'refused'; ran: boolean; status: string; stage: string | null; say: string
  skill: string; name: string; version: string; params: Record<string, number>; args: Record<string, string>; real_ok: boolean
  scale?: number | null; min_scale?: number; form?: string | null; refused?: boolean
  cause?: { pair?: string; dist_mm?: number; need_mm?: number; at?: string; say?: string; bound?: string; label?: string; hit?: string } | null
  unsafe?: string[]; notes?: string[]; contacts?: string[]; clearance_violations?: number
  clearance?: { gap_mm: number; self_gap_mm: number; min_gap_mm: number | null; worst: { pair: string; dist_mm: number; need_mm: number; stage?: string }[] }
  guard?: { ticks: number; top_speed_rad_s: number; cap_rad_s: number; refused: string | null }
  timing: Timing; times?: Record<string, number | null>; ways?: Record<string, { way?: string; s?: number } | null>
  fit?: { form: string; scale: number; ok: boolean; at?: string; pair?: string; dist_mm?: number }[]
  outcome?: string; why_not?: string | null; item?: string; task?: string; judge?: Record<string, unknown>
  rehearsal?: { ok?: boolean; label?: string; grip?: string; why?: string; t_sim_s?: number; wall_s?: number }; tries?: number
  stand?: { step?: { dx: number; dy: number; dyaw: number } | null; dist_m?: number; why?: string } | null
  setup?: { ok: boolean; task: string; label: string } | null; safety?: string | null
  sim_s: number; wall_s: number; frames: number
}
export interface RunView {
  id: string; mode: 'run' | 'scene'; spec: RunSpec; key: string | null; state: 'running' | 'done' | 'error'
  progress: { sim_s?: number; doing?: string }; error: string | null; result: Result | null; scene: SceneMsg | null
  started: number; ended: number | null; frames: Frames
}
export interface Check { name: string; ok: boolean; why: string }
export interface SpeedNow { mode: string; cap_rad_s: number; link_m_s: number | null }
export interface Clearance { ok: boolean; who: string; when: string; speed_rad_s: number; speed_mode: string; name?: string }
export interface LastPlay { ok: boolean; why: string; skill: string; at: number; fatal?: boolean; record?: string | null; speed_mode?: string
  tracking?: { arm?: { max_mrad: number; p95_mrad: number; worst_joint: string }; head?: { path_max_mrad: number }; samples?: number }
  abort?: { kind: string; why: string } | null; start?: { joint: string; off_rad: number } }
export interface PlayState { checks: Check[]; ok: boolean; last: LastPlay | null; speed?: SpeedNow; rehearsed?: number | null
  clearance?: Clearance | null; real_ok?: boolean | null }

export async function postJson<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const text = await r.text()
  let data: unknown = null
  try { data = JSON.parse(text) } catch { /* the error text below */ }
  if (!r.ok) throw new Error((data as { error?: string } | null)?.error || `${url}: ${r.status} ${text.slice(0, 200)}`)
  return data as T
}
