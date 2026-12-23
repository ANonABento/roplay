/* What the robot is doing now, as a task (plan console_redesign_1213 f1, M8): talk, pick, gesture, or idle; which Live
   layout that asks for; and the refusal the task card keeps on screen (user Q9: a toast plus a sticky card until the
   next action). Pure functions of plain inputs (tested in task.test.ts); pages/operate reads the store into them.

   Where the task comes from (all already on the page, nothing new asked of the robot):
   - a skill playing on the robot (the console's own Play: `homing` "playing X on the robot", its progress) → gesture;
   - the voice session's tool running (the conversation model's `arm`, from the `[voice] tool` lines): its name says
     the kind (TOOL_TASK: pick / place / fetch → pick, act → gesture);
   - the session's base job (the nav lane's status, M10: go_to / follow) → nav;
   - a ping-pong stage publishing (a script on the Thor, M11) → rally;
   - otherwise a live session is a talk, or a pick when its scenario uses the arm (cleanup, fast food);
   - no session and nothing running → idle (the layout of the session picked next).
   A task that pushed a layout (pick, gesture) keeps it HOLD_MS after it ends, so a 2 s gesture between turns does not
   flip the screen back and forth. */
import type { Ev } from './events'
import type { LayoutId } from './layouts'

export type TaskKind = 'idle' | 'talk' | 'pick' | 'gesture' | 'nav' | 'rally'
export interface Task { kind: TaskKind; label: string; pushed: boolean; detail?: string }

/** A voice tool's name → the task it is (an unknown tool leaves the session's own kind). */
export const TOOL_TASK: Record<string, TaskKind> = {
  pick: 'pick', place: 'pick', fetch: 'pick', put: 'pick', put_back: 'pick', bin: 'pick', give: 'pick', look: 'pick', grab: 'pick',
  act: 'gesture', gesture: 'gesture', rest: 'gesture', wave: 'gesture',
  go_to: 'nav', follow: 'nav', remember_place: 'nav',
}
/** The kinds a running task pushes as its own layout. */
const PUSHED: TaskKind[] = ['pick', 'gesture', 'nav']
/** A pushed layout stays this long after its task ends (anti-flicker; a turn's gesture is ~2-4 s). */
export const HOLD_MS = 6000

export interface TaskInput {
  sessionLive: boolean
  scenarioUsesArm: boolean  // the live session's scenario (else the next one's) moves the arm on the table
  homing: string | null  // the console's own job ("playing wave on the robot", "driving the arms to …")
  tool: string | null  // the voice tool running, as the conversation shows it ("fetch red can", "act wave")
  skill: string | null  // the console's skill play in progress (its gesture name)
  nav?: string | null  // the session's base job (the nav lane: "go_to:shelf" / "follow")
  rally?: string | null  // a ping-pong stage publishing now (its name: "glide")
}

const PLAYING = /^playing (.+) on the robot/

export function taskOf(i: TaskInput): Task {
  const playing = i.skill || (i.homing && PLAYING.exec(i.homing)?.[1]) || null
  if (playing) return { kind: 'gesture', label: `playing ${playing}`, pushed: true, detail: playing }
  if (i.rally) return { kind: 'rally', label: `ping pong: ${i.rally}`, pushed: true, detail: i.rally }
  if (i.nav) return { kind: 'nav', label: i.nav.replace(/^go_to:/, 'driving to '), pushed: true, detail: i.nav }
  if (i.tool) {
    const [name, ...arg] = i.tool.split(' ')
    const kind = TOOL_TASK[name]
    if (PUSHED.includes(kind)) return { kind, label: i.tool, pushed: true, detail: arg.join(' ') || undefined }
  }
  if (i.sessionLive) return i.scenarioUsesArm ? { kind: 'pick', label: 'session: picks on the table', pushed: false } : { kind: 'talk', label: 'session: talking', pushed: false }
  return { kind: 'idle', label: 'no task', pushed: false }
}

/** The layout a task asks for (idle: the one the next session will use). */
export function layoutOfTask(t: Task, scenarioUsesArm: boolean): LayoutId {
  return t.kind === 'idle' ? (scenarioUsesArm ? 'pick' : 'talk') : t.kind
}

export interface LayoutPick { id: LayoutId; auto: LayoutId; pinned: boolean; until: number; why: string }
/** The layout shown now: a pin wins (and says what the task would show); else the task's, a pushed one held HOLD_MS. */
export function nextLayout(prev: { auto: LayoutId; until: number } | null, t: Task, scenarioUsesArm: boolean, pin: LayoutId | null, nowMs: number): LayoutPick {
  const want = layoutOfTask(t, scenarioUsesArm)
  let auto = want, until = 0
  if (t.pushed) until = nowMs + HOLD_MS
  else if (prev && prev.until > nowMs && prev.auto !== want) { auto = prev.auto; until = prev.until }
  const why = t.pushed || auto === want ? t.label : `${t.label} (holding ${auto} a moment after the task)`
  return pin ? { id: pin, auto, pinned: true, until, why } : { id: auto, auto, pinned: false, until, why }
}

/** The refusal the task card keeps on screen: the newest one with no action of this page after it (a command from this
 *  page with a higher seq: the operator did something), and not dismissed. Order is the server's seq: a command's event
 *  is made before the command is handled, so a refused command's own event never clears its refusal. */
export function stickyRefusal(events: Ev[], myPage: string | null, dismissed: ReadonlySet<string>): Ev | null {
  let lastAction = -1, lastBoot = -1
  for (const e of events) if (e.kind === 'command' && myPage && e.by_page === myPage && (e.boot > lastBoot || e.boot === lastBoot && e.seq > lastAction)) { lastBoot = e.boot; lastAction = e.seq }
  for (let i = events.length - 1; i >= 0; i--) {
    const e = events[i]
    if (e.kind !== 'refusal') continue
    if (e.boot < lastBoot || e.boot === lastBoot && e.seq < lastAction) return null  // an action came after it
    return dismissed.has(e.boot + ':' + e.seq) ? null : e
  }
  return null
}

/** Has this page acted (sent a command) since `ev`? Then its refusal toast closes (polish 12-14 #5): the operator moved on. */
export function actedSince(events: Ev[], myPage: string | null, ev: Ev): boolean {
  if (!myPage) return false
  return events.some(e => e.kind === 'command' && e.by_page === myPage && (e.boot > ev.boot || e.boot === ev.boot && e.seq > ev.seq))
}

/** A page that shows the sticky refusal card (Live's task card) registers here while it is on screen; a refusal that
 *  card shows is not toasted too (polish 12-14 #4: once on screen, kept in Activity). */
export const stickyHost = { n: 0 }
export const shownAsSticky = (ev: Ev, events: Ev[], myPage: string | null, hostOn: boolean): boolean => {
  if (!hostOn || ev.kind !== 'refusal') return false
  const s = stickyRefusal(events, myPage, new Set())
  return !!s && s.boot === ev.boot && s.seq === ev.seq
}

/* ---- the talk card: the last turn's latency (from the conversation's chips) */
export interface TurnTimes { stt: number | null; llm: number | null; llm1st: number | null; tts1st: number | null; firstAudio: number | null }
const ms = (chips: string[], rx: RegExp) => { for (const c of chips) { const m = rx.exec(c); if (m) return parseFloat(m[1]) } return null }
/** A turn's timings from its bubbles' chips ("stt 220ms" on the customer's, "llm 1st 180ms" / "first audio 0.82s" on the
 *  reply's). Seconds as ms. */
export function turnTimes(custChips: string[], botChips: string[]): TurnTimes {
  const fa = ms(botChips, /^first audio ([\d.]+)s$/)
  return { stt: ms(custChips, /^stt (\d+)ms$/), llm: ms(botChips, /^llm (\d+)ms$/), llm1st: ms(botChips, /^llm 1st (\d+)ms$/),
    tts1st: ms(botChips, /^tts 1st (\d+)ms$/), firstAudio: fa == null ? null : Math.round(fa * 1000) }
}
