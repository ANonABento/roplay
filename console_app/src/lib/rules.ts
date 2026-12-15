/* The safety and driving rules as plain functions of state: no sockets, no DOM, so they are unit
   tested (rules.test.ts). safety.ts and nav.ts feed them the live state. The robot enforces the same
   rules itself; these decide what the page offers and sends. */

export type Gate = [kind: string, why: string] | null | undefined  // undefined: not heard yet; null: open
export type Slot = 'A' | 'B' | 'C'
export type Mode = 'off' | 'start' | 'go' | 'pause' | 'resume' | 'reset' | 'end' | 'stop'
export interface SafetyState { gate: Gate; lost: boolean; session: { live: boolean; busy: string | null; homing?: string | null; state?: string; error?: { step?: string; label?: string } | null } }

/* Three buttons. Taps only make things safer; releasing motion or ending the demo needs a 1 s hold:
                  [Space]               [R]                         [E]
     START        START (hold): only    RESET (hold)                END SESSION (hold)
                  at the start pose
     MOVING/IDLE  PAUSE (tap)           greyed: PAUSE first         END SESSION (hold)
     PAUSED       RESUME (hold)         RESET (hold)                END SESSION (hold)
     STOPPED      greyed                RESET (hold)                END SESSION (hold)
     RESETTING    PAUSE (tap)           greyed                      END SESSION (hold)
   The session (Start session on the Session page) adds two: while it is STARTING all three are greyed and
   only the red STOP ("STOP START", Esc) ends the start (12-15: no second STOP on the third button); READY (loaded, voice muted, gate at START) turns START into
   GO (hold): the gate opens and the voice is unmuted -- it greets. */
export function slotMode(s: SafetyState, slot: Slot): Mode {
  const kind = s.gate ? s.gate[0] : null, busy = !!s.session.homing
  if (s.lost || s.gate === undefined) return 'off'
  if (s.session.state === 'starting') return 'off'  // the red STOP ("STOP START") ends the start: no second STOP (user 12-15)
  if (slot === 'A') return kind === 'stop' ? 'off' : kind === 'pause' ? 'resume'
    : kind === 'start' ? (busy ? 'off' : s.session.state === 'ready' ? 'go' : 'start') : 'pause'
  if (slot === 'B') return kind && !busy ? 'reset' : 'off'
  return s.session.live && !s.session.busy ? 'end' : 'off'
}
export const HOLD: Partial<Record<Mode, boolean>> = { start: true, go: true, reset: true, resume: true, end: true }

/** Press-and-hold. A tap mode sends at once; a hold mode sends after 1 s unless released, and is
 *  dropped (never sent) if the slot's meaning changes under it. One hold per slot: a key that is still
 *  down can't start a second one. */
export function makeHolds(opts: { mode: (slot: Slot) => Mode; send: (m: Mode) => void; holding?: (slot: Slot, on: boolean) => void; after?: (slot: Slot, m: Mode) => void; ms?: number }) {
  const holds: Record<Slot, null | { mode: Mode; t: ReturnType<typeof setTimeout> }> = { A: null, B: null, C: null }
  const show = (s: Slot, on: boolean) => opts.holding?.(s, on)
  return {
    press(slot: Slot) {
      const m = opts.mode(slot)
      if (m === 'off') return
      if (!HOLD[m]) { opts.send(m); return }
      if (holds[slot]) return
      show(slot, true)
      holds[slot] = { mode: m, t: setTimeout(() => { holds[slot] = null; show(slot, false); opts.after?.(slot, m); opts.send(m) }, opts.ms ?? 1000) }
    },
    cancel(slot?: Slot) {
      for (const s of slot ? [slot] : (['A', 'B', 'C'] as Slot[])) if (holds[s]) { clearTimeout(holds[s]!.t); holds[s] = null; show(s, false) }
    },
    /** Call on every state change: a hold whose meaning changed is dropped. */
    recheck() { for (const s of ['A', 'B', 'C'] as Slot[]) if (holds[s] && holds[s]!.mode !== opts.mode(s)) this.cancel(s) },
    active: (slot: Slot) => !!holds[slot],
  }
}

/* ---- driving: one gated base move per 1 s hold, only from START, never blind */
export type Side = 'front' | 'back' | 'left' | 'right'
export type Clearance = Record<Side, number>
export const TURN = 15, MARGIN = 0.15, TURN_CLEAR = 0.2
export const DIRS: Record<string, [number, number, number, Side?]> = { f: [1, 0, 0, 'front'], b: [-1, 0, 0, 'back'], l: [0, 1, 0, 'left'], r: [0, -1, 0, 'right'], ccw: [0, 0, TURN], cw: [0, 0, -TURN] }

export interface DriveState extends SafetyState { robot: { feed?: string; power?: { plug?: number } }; lidarFresh: boolean }
/** Why the base may not move at all now (null: it may; '' while it is already driving). */
export function driveBlock(s: DriveState): string | null {
  const gate = s.gate
  if (s.lost) return 'no link'
  if (s.session.homing) return s.session.homing === 'driving the base' ? '' : `busy: ${s.session.homing}`
  if (!gate || gate[0] !== 'start') return gate && gate[0] === 'stop' ? 'STOPPED: RESET first' : gate && gate[0] === 'pause' ? 'PAUSED' : 'a task is running: drive only from READY'
  if (s.robot.power?.plug === 1) return 'unplug the charger to drive'
  if (s.robot.feed !== 'running') return 'no robot data'
  if (!s.lidarFresh) return 'no LiDAR view: no driving blind'
  return null
}
/** Why this step won't fit (null: it fits). A turn needs TURN_CLEAR all round. */
export function stepBlock(c: Clearance | null, d: string, step: number): string | null {
  if (!c) return 'no clearance yet'
  const v = DIRS[d], all = Math.min(c.front, c.back, c.left, c.right)
  if (v[2]) return all < TURN_CLEAR ? `too close to turn (${all.toFixed(2)} m)` : null
  const room = c[v[3]!]
  return room < step + MARGIN ? `${v[3]}: ${room.toFixed(2)} m clear, a ${step * 100} cm step needs ${(step + MARGIN).toFixed(2)}` : null
}
const wrapA = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))
export interface Station { x: number; y: number; yaw: number; boot?: string }
export interface Pose2 { x: number; y: number; yaw: number }
/** Why driving to this station is refused (null: go). At most 2 m, and it must fit. */
export function stationBlock(st: Station | undefined, p: Pose2 | null, boot: string | undefined, c: Clearance | null): string | null {
  if (!st) return 'no such station'
  if (!p) return 'turn Odometry on'
  if (st.boot && boot && st.boot !== boot) return 'saved before the robot restarted'
  const dx = Math.cos(p.yaw) * (st.x - p.x) + Math.sin(p.yaw) * (st.y - p.y), dy = -Math.sin(p.yaw) * (st.x - p.x) + Math.cos(p.yaw) * (st.y - p.y)
  const dist = Math.hypot(dx, dy)
  if (dist > 2) return `${dist.toFixed(2)} m away: at most 2 m`
  const side: Side = Math.abs(dx) >= Math.abs(dy) ? (dx > 0 ? 'front' : 'back') : (dy > 0 ? 'left' : 'right')
  if (c && dist >= 0.01 && c[side] < dist + MARGIN) return `${side}: ${c[side].toFixed(2)} m clear, the station is ${dist.toFixed(2)} m away`
  if (c && Math.abs(wrapA(st.yaw - p.yaw)) > 0.035 && Math.min(c.front, c.back, c.left, c.right) < TURN_CLEAR) return 'too close to turn there'
  return null
}

/* ---- the chrome's safety bar (user 12-15: "I liked the old pause reset start thing"): the three slot buttons of the
   table above (A Space, B R, C E), each greyed when 'off', a hold mode filling over 1 s through the same makeHolds as
   its key, so a button always does what its key does (tested), plus the red latched STOP (Esc). Start session is on
   the Session page (its Start button, or G); a robot fault opens from the faults chip. The robot still decides. */
export const KEY: Record<Slot, string> = { A: 'Space', B: 'R', C: 'E' }
export const OFF_LABEL: Record<Slot, string> = { A: 'PAUSE', B: 'RESET', C: 'END SESSION' }
export const LABEL: Record<Mode, string> = { off: '', start: 'START', go: 'GO', pause: 'PAUSE', reset: 'RESET', resume: 'RESUME', end: 'END SESSION', stop: 'STOP' }
export interface SlotButton { slot: Slot; mode: Mode; label: string; key: string; off: boolean; hold: boolean }
/** What a slot's button shows now: its label (when 'off', greyed, with its resting word), its key, a tap or a hold. */
export function slotButton(s: SafetyState, slot: Slot): SlotButton {
  const mode = slotMode(s, slot)
  return { slot, mode, label: mode === 'off' ? OFF_LABEL[slot] : LABEL[mode], key: KEY[slot], off: mode === 'off', hold: !!HOLD[mode] }
}

/* ---- the primary action per state (plan console_redesign_1213 e3). Since 12-15 not a chrome button: the Session page's
   Start button (Start session / Retry from <step>), the G key, the palette and Setup's hints read it. */
export type PrimaryId = 'none' | 'clear_fault' | 'reset' | 'start_session' | 'retry' | 'go' | 'start' | 'pause' | 'resume'
export interface Primary { id: PrimaryId; label: string; hint: string; key?: string; slot?: Slot; hold?: boolean }
export interface ChromeState extends SafetyState { fault?: boolean }

const none = (label: string, hint: string): Primary => ({ id: 'none', label, hint })

export function primaryAction(s: ChromeState): Primary {
  const kind = s.gate ? s.gate[0] : null, st = s.session.state, homing = s.session.homing
  if (s.lost || s.gate === undefined) return none(s.gate === undefined ? 'Connecting…' : 'Reconnecting…', 'no link to the robot: it stopped itself (dead-man)')
  if (st === 'starting') return none('Starting…', 'the start steps run (the state line shows them); STOP ends the start')
  if (kind === null) return { id: 'pause', label: 'Pause', key: 'Space', slot: 'A', hint: 'the arms hold their pose; hold Space to resume' }
  if (s.fault) return { id: 'clear_fault', label: 'Clear fault', hint: 'the robot reports a fault: open the fault list (nothing moves)' }
  if (kind === 'stop') return homing ? none('Busy…', homing) : { id: 'reset', label: 'Reset to start pose', key: 'R', slot: 'B', hold: true, hint: 'hold 1 s: drive the arms to the start pose, then wait' }
  if (kind === 'pause') return { id: 'resume', label: 'Resume', key: 'Space', slot: 'A', hold: true, hint: 'hold 1 s: the task carries on' }
  if (homing) return none('Busy…', homing)
  if (st === 'ready') return { id: 'go', label: 'GO', key: 'Space', slot: 'A', hold: true, hint: 'hold 1 s: open the gate and unmute the voice (it greets)' }
  if (s.session.busy) return none('Busy…', 'session ' + s.session.busy)
  if (s.session.live) return { id: 'start', label: 'START', key: 'Space', slot: 'A', hold: true, hint: 'hold 1 s: carry on (the arms must be at the start pose)' }
  // the failed start again from its failed step (M5: the server keeps what still holds, e.g. a RESET at START)
  if (st === 'error') return { id: 'retry', label: s.session.error?.label ? `Retry from ${retryWord(s.session.error.label)}` : 'Retry the start', key: 'G',
    hint: 'the last start failed (the Session page shows where and why): fix that, then retry from that step; the steps that still hold are kept' }
  return { id: 'start_session', label: 'Start session', key: 'G', hint: 'start the session picked on the Session page' }
}

/** A failed step's label, short enough for the Start button ("Robot connection (GDK)" -> "robot connection"). */
export const RETRY_WORDS = 3
export function retryWord(label: string): string {
  return label.replace(/\s*\(.*?\)\s*/g, ' ').trim().split(/\s+/).slice(0, RETRY_WORDS).join(' ').toLowerCase()
}

/** May PAUSE be pressed (something can move)? Otherwise it shows, inert, with why. */
export const pauseOn = (s: SafetyState) => slotMode(s, 'A') === 'pause'

/** Three buttons in the chrome (user 12-15: "start/pause/resume, stop/reset, end"): STOP and RESET share one place.
 *  It is RESET (slot B, hold R) only where STOP has nothing to halt -- latched STOPPED, or waiting at START -- and STOP
 *  (tap, Esc) everywhere else: moving, idle with the gate open, paused, resetting, a session starting, the link lost.
 *  The keys are unchanged (Esc always STOP when escStops, R always RESET when slotMode B says so). */
export function stopShowsReset(s: SafetyState): boolean {
  if (s.lost || s.gate === undefined || s.session.state === 'starting') return false
  const kind = s.gate ? s.gate[0] : null
  return (kind === 'stop' || kind === 'start') && slotMode(s, 'B') === 'reset'
}

/** STOP is never disabled; its words follow the state. */
export function stopLabel(s: SafetyState): string {
  if (s.lost) return 'LINK LOST'
  if (s.session.state === 'starting') return 'STOP START'
  return s.gate && s.gate[0] === 'stop' ? 'STOPPED' : 'STOP'
}

/** Does Esc send STOP now? Whenever something moves or may move (gate open, paused task, a RESET or a start running).
 *  At START with nothing running (and when already stopped) Esc only closes what is open: a STOP there would only
 *  latch a robot that is still, and cost a RESET. */
export function escStops(s: SafetyState): boolean {
  const kind = s.gate ? s.gate[0] : null
  return s.gate === null || kind === 'pause' || s.session.state === 'starting' || !!s.session.homing
}
