/* The safety and driving rules as plain functions of state: no sockets, no DOM, so they are unit
   tested (rules.test.ts). safety.ts and nav.ts feed them the live state. The robot enforces the same
   rules itself; these decide what the page offers and sends. */

export type Gate = [kind: string, why: string] | null | undefined  // undefined: not heard yet; null: open
export type Slot = 'A' | 'B' | 'C'
export type Mode = 'off' | 'start' | 'go' | 'pause' | 'resume' | 'reset' | 'end' | 'stop'
export interface SafetyState { gate: Gate; lost: boolean; session: { live: boolean; busy: string | null; homing?: string | null; state?: string } }

/* Three buttons. Taps only make things safer; releasing motion or ending the demo needs a 1 s hold:
                  [Space]               [R]                         [E]
     START        START (hold): only    RESET (hold)                END SESSION (hold)
                  at the start pose
     MOVING/IDLE  PAUSE (tap)           greyed: PAUSE first         END SESSION (hold)
     PAUSED       RESUME (hold)         RESET (hold)                END SESSION (hold)
     STOPPED      greyed                RESET (hold)                END SESSION (hold)
     RESETTING    PAUSE (tap)           greyed                      END SESSION (hold)
   The session (Start session on the Setup bar) adds two: while it is STARTING only STOP (a tap, on
   the third button: it ends the start); READY (loaded, voice muted, gate at START) turns START into
   GO (hold): the gate opens and the voice is unmuted -- it greets. */
export function slotMode(s: SafetyState, slot: Slot): Mode {
  const kind = s.gate ? s.gate[0] : null, busy = !!s.session.homing
  if (s.lost || s.gate === undefined) return 'off'
  if (s.session.state === 'starting') return slot === 'C' ? 'stop' : 'off'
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
