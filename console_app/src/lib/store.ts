/* One store for everything the robot tells the page. The safety socket (/ws) and the robot-data
   socket (/feed) write into it; components only read it and send commands. */
import type { HbHealth } from './heartbeat'
import type { Bye, ServerId } from './version'
import { create } from 'zustand'
import type { ArmLive } from './arm'
import type { Ev, Owner } from './events'
import type { FaultsMsg } from './faults'
import type { NavMsg } from './navmap'
import type { RallyMsg } from './rally'
import type { FactoryRuns } from '../pages/factory/format'

/** The motion gate: undefined = not heard yet, null = open (a task may move), else [kind, why]. */
export type Gate = [kind: 'start' | 'pause' | 'stop' | string, why: string] | null | undefined
export type Screen = 'Setup' | 'Operate' | 'Places' | 'Runs' | 'System' | 'Factory'  // the pages (App.tsx PAGES; 'System' is labelled Robot)
export type RobotTab = 'settings' | 'health'  // Robot's two halves: every setting (M2) | health, logs, ramp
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
  replay: string | null  // always null since the replay server was removed (link.ts still fills it from the hello)
  arm: ArmLive | null | undefined  // the real arm's live status (arm.ts; undefined: not heard yet, null: no arm process)
  // the skill bench's robot play (console/bench.py): where the play is (plan tick, state), its result, the last clearance
  skillProgress: SkillProgress | null
  skillPlay: Record<string, any> | null
  skillClear: Record<string, any> | null
  // the event spine (events.ts): this page's id, the events so far, who moves the robot, who has control
  page: string | null; events: Ev[]; owner: Owner | null; lease: Lease | null
  drawer: boolean  // the Activity drawer is open
  robotTab: RobotTab
  settingFocus: string | null  // the setting a chip or a fix pointed at (Robot -> Settings scrolls to it)
  faults: FaultsMsg | null  // the robot's own faults as alarms (server: faults.py FaultWatch; null: not heard yet)
  faultsOpen: boolean  // the fault drawer (the faults chip, Clear fault) is open
  skillsetsN: number  // bumped when a persona's or scenario's skill set changed (the server's skillsets message)
  sheetFocus: string | null  // a Session side sheet a fix pointed at ('setup/skills': the skill-set drawer)
  palette: boolean  // the command palette (Cmd-K, M7) is open
  keysOpen: boolean  // the keyboard sheet (?) is open
  pageGen: number  // bumped to make the page again (a link into another view of the page already open: K on Factory)
  layoutPin: string | null  // the Live layout the operator pinned (M8, layouts.ts; null: the task sets it). Per laptop
  nav: NavMsg | null  // the session's nav lane (navdesk.py, M10): where the base is, its job, the places (null: not heard)
  rally: RallyMsg | null  // a ping-pong stage's live status and the newest runs (rallydesk.py, M11; null: not heard)
  factoryRuns: FactoryRuns | null  // this console's factory runs and whether it may start one (factorydesk.py, M11)
  server: ServerId | null  // which console answered (its boot, the bundle it serves; version.ts, r3)
  bye: Bye | null  // the console said it is stopping (a restart / a deploy), when (Date.now())
}
/** Which page may command (the server's lease): its holder and every open page's heartbeat age (the dead-man chip). */
export interface Lease { holder: string | null; pages: { id: string; hb_ms: number | null; holder: boolean }[]; hb?: HbHealth }
export interface SkillProgress { gesture: string; k: number; n: number; t_plan: number; duration_s: number; state: string; at: number }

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
  skillProgress: null, skillPlay: null, skillClear: null,
  page: null, events: [], owner: null, lease: null, drawer: false, robotTab: robotTabFromHash(), settingFocus: focusFromHash(),
  faults: null, faultsOpen: false, skillsetsN: 0, sheetFocus: null,
  palette: false, keysOpen: false, pageGen: 0, nav: null, rally: null, factoryRuns: null, server: null, bye: null, layoutPin: prefs.get<string | null>('layoutPin', null),  // (layoutpin.ts reads it through validPin)
}))
export const get = useStore.getState
export const set = useStore.setState

function screenFromHash(): Screen {
  const h = location.hash.slice(1).split('/')[0]
  return h === 'setup' ? 'Setup' : h === 'places' || h === 'navigation' ? 'Places' : h === 'runs' ? 'Runs' : h === 'robot' || h === 'system' || h === 'ramp' ? 'System' : h === 'factory' || h === 'library' || h === 'bench' || h === 'skills' || h === 'objects' || h === 'safety' ? 'Factory' : 'Operate'  // (old links: #ramp is on System, #navigation on Places)
}
/** A link to one setting (#robot/settings/contact, typed, bookmarked or reloaded) opens it marked, as a chip's click
 *  does (goTo). */
function focusFromHash(): string | null {
  return /^#(?:robot|system)\/settings\/([\w-]+)/.exec(location.hash)?.[1] ?? null
}
function robotTabFromHash(): RobotTab {
  return /^#(robot|system)\/settings/.test(location.hash) ? 'settings' : 'health'
}
const HASH: Record<Screen, string> = { Setup: 'setup', Operate: 'live', Places: 'places', Runs: 'runs', System: 'robot', Factory: 'factory' }  // (#operate still opens Live)
export function go(s: Screen, tab?: RobotTab) {
  set(tab ? { screen: s, robotTab: tab } : { screen: s })
  const t = s === 'System' ? '/' + get().robotTab : ''
  try { history.replaceState(null, '', '#' + HASH[s] + t) } catch { /* file:// */ }
}
/** Skills (Factory → Library → Skills): the Factory page opens on the view its link names, so it is made again. */
export function goSkills() {
  set({ screen: 'Factory', pageGen: get().pageGen + 1 })
  try { history.replaceState(null, '', '#skills') } catch { /* file:// */ }
}
/** A place a fix or a chip points to ("robot/settings/speed", "robot/settings", "setup", "factory", "skills", "live",
 *  "places"). */
export function goTo(where: string) {
  const [p, t, key] = where.split('/')
  if (p === 'skills') return goSkills()
  const s: Screen | undefined = p === 'robot' ? 'System' : p === 'setup' ? 'Setup' : p === 'places' ? 'Places' : p === 'runs' ? 'Runs' : p === 'factory' ? 'Factory' : p === 'live' || p === 'operate' ? 'Operate' : undefined
  if (!s) return
  if (key) set({ settingFocus: key })
  if (s === 'Setup' && t) set({ sheetFocus: t })  // a Session side sheet ("setup/skills")
  go(s, s === 'System' && (t === 'settings' || t === 'health') ? t : undefined)
}
addEventListener('hashchange', () => set({ screen: screenFromHash(), robotTab: robotTabFromHash(), ...(focusFromHash() ? { settingFocus: focusFromHash() } : {}) }))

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
export const now = () => Date.now() / 1000 + clockOff
export const robotToLocal = (t: number) => (t - clockOff) * 1000


export function toggleOdom() { const v = !get().odom; set({ odom: v }); prefs.set('odom', v) }
