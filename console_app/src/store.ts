/* One store for everything the robot tells the page. The safety socket (/ws) and the robot-data
   socket (/feed) write into it; components only read it and send commands. */
import { create } from 'zustand'
import type { ArmLive } from './arm'

/** The motion gate: undefined = not heard yet, null = open (a task may move), else [kind, why]. */
export type Gate = [kind: 'start' | 'pause' | 'stop' | string, why: string] | null | undefined
export type Screen = 'Setup' | 'Operate' | 'System' | 'Replay' | 'Ramp' | 'Navigation' | 'Runs'  // Navigation, Runs: the next app's pages (v2 shows them as panes)
export type Level = 'ok' | 'warn' | 'bad'

export interface Persona { id: string; name: string; base?: string; mood?: string; greet?: string; words?: string[]; words_by_scenario?: Record<string, string[]>; [k: string]: unknown }
/** One editable persona setting, as the server describes it (persona_fields). */
export interface PField { path: string; label: string; group: string; kind: 'bool' | 'choice' | 'number' | 'int' | 'lines' | 'longtext' | 'rgb' | 'text' | string; uses: string; help?: string; choices?: string[]; min?: number; max?: number; step?: number }
/** The job half of a scenario (configs/scenarios/<id>.yaml job:), as the brain gets it. */
export interface Job { prompt?: string; greeting?: string; menu?: Record<string, string>; deliver?: string; finish?: string; words?: Record<string, string>; rules?: string; stations?: Record<string, string>; home?: string; bin_at?: string; actions?: Record<string, string>; vocab?: string[] }
/** A scripted customer for the sim / bench (not Go live). */
export interface ScenarioTest { test_id: string; summary?: string; persona?: string | null; scene?: Record<string, any>; customer?: { at: number | string; say: string }[]; checks?: Record<string, any> }
/** What the robot does (one of two choices; the persona is the other). */
export interface Scenario { id: string; name: string; summary?: string; venue?: string; error?: string; options?: Record<string, any>; scene?: Record<string, any>; job?: Job; tests?: ScenarioTest[]; persona_overrides?: Record<string, any>; [k: string]: unknown }
/** One start-up step of Start session (the server's flow.py): pending / running / ok / fail. */
export interface Step { id: string; label: string; state: 'pending' | 'running' | 'ok' | 'fail' | string; detail: string; at: number | null }
/** The session's one state (flow.py): off -> starting -> ready -> (GO) -> live -> ended; a failed step: error. */
export type SessionState = 'off' | 'starting' | 'ready' | 'live' | 'ended' | 'error'
export interface Session { live: boolean; busy: string | null; ready?: boolean; state?: SessionState; steps?: Step[]; error?: { step: string; label: string; why: string } | null; ended_why?: string | null; persona?: string; role?: string; scenario?: string; scenario_name?: string; mode?: string; tts?: string; since?: number; homing?: string | null; start_pose?: string; ended?: { why: string; crash?: boolean } | null; voice?: 'live' | 'paused' | 'ending' | 'muted'; [k: string]: unknown }
export interface Health { procs?: Record<string, boolean>; robot?: any; llm?: any; llms?: Record<string, any>; running?: Record<string, string>; gpu?: { pct: number; temp: number }; cpu?: number; console_cpu?: number; disk?: { free_gb: number; pct: number }; [k: string]: unknown }
export interface Setup { settings: Record<string, any>; brains: any[]; poses: Record<string, any>; words?: any; models?: any; endpoints?: Record<string, string>; llm_job?: any; start_joints?: Record<string, number> | null; [k: string]: unknown }

export interface State {
  linkUp: boolean; lost: boolean; rtt: number | null
  gate: Gate; gateSince: number | null; active: string | null
  health: Health; session: Session; setup: Setup
  personas: Persona[]; scenarios: Scenario[]
  llmUrl: string; model: string | null; startJoints: Record<string, number> | null; logPath: string
  screen: Screen
  convVersion: number; logVersion: number  // bumped when the mutable conversation / log models change
  holding: Record<'A' | 'B' | 'C', boolean>
  pfields: { groups: string[]; fields: PField[] }
  ttsSize: string | null  // the voice model the robot runs now
  llmTest: { ok: boolean; reply?: string; err?: string; brain: string; ms: number; tokens?: number } | null
  saidN: number  // bumped when a preview / speaker test has finished playing
  odom: boolean  // read odometry (TF costs the robot ~5 % of a core): 3D Sim and Navigation share it
  lastDrive: { at: number; what: string; why: string } | null
  replay: string | null  // the server replays a saved robot day (server.py --replay <dir>): no robot
  arm: ArmLive | null | undefined  // the real arm's live status (arm.ts; undefined: not heard yet, null: no arm process)
}

/** Per-laptop preferences (layout, camera quality, ...). Never safety state. */
export const prefs = {
  get<T>(k: string, d: T): T { try { const v = localStorage.getItem('v2:' + k); return v === null ? d : JSON.parse(v) } catch { return d } },
  set(k: string, v: unknown) { try { localStorage.setItem('v2:' + k, JSON.stringify(v)) } catch { /* private window */ } },
}

export const useStore = create<State>(() => ({
  linkUp: false, lost: true, rtt: null,
  gate: undefined, gateSince: null, active: null,
  health: {}, session: { live: false, busy: null }, setup: { settings: {}, brains: [], poses: {} },
  personas: [], scenarios: [],
  llmUrl: 'the LLM server', model: null, startJoints: null, logPath: '',
  screen: screenFromHash(),
  convVersion: 0, logVersion: 0,
  holding: { A: false, B: false, C: false },
  pfields: { groups: [], fields: [] }, ttsSize: null,
  llmTest: null, saidN: 0, odom: prefs.get('odom', false), lastDrive: null, replay: null, arm: undefined,
}))
export const get = useStore.getState
export const set = useStore.setState

function screenFromHash(): Screen {
  const h = location.hash.slice(1)
  return h === 'setup' ? 'Setup' : h === 'system' ? 'System' : h === 'ramp' ? 'Ramp' : h === 'navigation' ? 'Navigation' : h === 'runs' ? 'Runs' : h === 'replay' ? 'Replay' : 'Operate'
}
export function go(s: Screen) {
  set({ screen: s })
  try { history.replaceState(null, '', '#' + s.toLowerCase()) } catch { /* file:// */ }
}
addEventListener('hashchange', () => set({ screen: screenFromHash() }))

/* Robot clock - laptop clock. A message that arrived late reads too low, so take the highest of the
   last 30 s. now() is the robot's clock (its log timestamps). */
const offs: [number, number][] = []
let clockOff = 0
export function clockSample(robotNow: number) {
  const t = Date.now() / 1000
  offs.push([t, robotNow - t])
  while (offs.length && t - offs[0][0] > 30) offs.shift()
  clockOff = Math.max(...offs.map(o => o[1]))
}
let clockAt: number | null = null  // the next console's Replay: the scrubber's time stands in for the robot's clock
export const now = () => clockAt ?? Date.now() / 1000 + clockOff
export const setReplayClock = (t: number | null) => { clockAt = t }
export const robotToLocal = (t: number) => (t - clockOff) * 1000


export function toggleOdom() { const v = !get().odom; set({ odom: v }); prefs.set('odom', v) }
