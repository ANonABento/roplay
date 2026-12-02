/* Safety: three buttons. Taps only make things safer; releasing motion or ending the demo needs a 1 s
   hold, and it must be a fresh press (the press that paused never resumes, even held down):
                  [Space]               [R]                         [E]
     START        START (hold): only    RESET (hold)                END SESSION (hold)
                  at the start pose
     MOVING/IDLE  PAUSE (tap)           greyed: PAUSE first         END SESSION (hold)
     PAUSED       RESUME (hold): the    RESET (hold)                END SESSION (hold)
                  task carries on
     STOPPED      greyed                RESET (hold)                greyed
     RESETTING    PAUSE (tap)           greyed                      END SESSION (hold)
   RESET cancels the task, drives the arms to the start pose (PAUSE holds it, like any motion) and
   lands in START: nothing starts by itself. The robot refuses out-of-order commands too; this page
   only mirrors its rules. Same logic as the classic page, line for line. */
import { get, set, useStore, go, now } from './store'
import { linkLost, send } from './link'

export type Slot = 'A' | 'B' | 'C'
export type Mode = 'off' | 'start' | 'pause' | 'resume' | 'reset' | 'end'
export const SLOTS: Slot[] = ['A', 'B', 'C']
export const KEY: Record<Slot, string> = { A: 'Space', B: 'R', C: 'E' }
export const OFF_LABEL: Record<Slot, string> = { A: 'PAUSE', B: 'RESET', C: 'END SESSION' }
export const LABEL: Record<Mode, string> = { off: '', start: 'START', pause: 'PAUSE', reset: 'RESET', resume: 'RESUME', end: 'END SESSION' }
export const HOLD: Partial<Record<Mode, boolean>> = { start: true, reset: true, resume: true, end: true }

export function slotMode(slot: Slot): Mode {
  const { gate, session } = get(), lost = linkLost(), kind = gate ? gate[0] : null, busy = !!session.homing
  if (lost || gate === undefined) return 'off'
  if (slot === 'A') return kind === 'stop' ? 'off' : kind === 'pause' ? 'resume' : kind === 'start' ? (busy ? 'off' : 'start') : 'pause'
  if (slot === 'B') return kind && !busy ? 'reset' : 'off'
  return session.live && !session.busy ? 'end' : 'off'
}

/** After END SESSION: back to Setup once the session has ended. */
export let navAfter: 'Operate' | 'Setup' | null = null
export const setNavAfter = (n: typeof navAfter) => { navAfter = n }

const holds: Record<Slot, null | { mode: Mode; t: number }> = { A: null, B: null, C: null }
function setHolding(slot: Slot, on: boolean) { set({ holding: { ...get().holding, [slot]: on } }) }

export function press(slot: Slot) {
  const m = slotMode(slot)
  if (m === 'off') return
  if (!HOLD[m]) { send(m); return }  // PAUSE: at once
  if (holds[slot]) return
  setHolding(slot, true)
  holds[slot] = {
    mode: m, t: window.setTimeout(() => {
      holds[slot] = null; setHolding(slot, false)
      if (slot === 'C') navAfter = 'Setup'
      send(m)
    }, 1000),
  }
}
export function cancelHold(slot?: Slot) {
  for (const s of slot ? [slot] : SLOTS) {
    if (holds[s]) { clearTimeout(holds[s]!.t); holds[s] = null }
    if (get().holding[s]) setHolding(s, false)
  }
}
// a hold whose meaning changed under it (the gate moved) is dropped, never sent as the new meaning
useStore.subscribe(() => { for (const s of SLOTS) if (holds[s] && holds[s]!.mode !== slotMode(s)) cancelHold(s) })
addEventListener('blur', () => cancelHold())

/** How long the gate has been in its state, "m:ss". */
export function held(): string {
  const since = get().gateSince
  if (!since) return ''
  const s = Math.max(0, Math.round(now() - since))
  return ` ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

export function stateLine(): { shape: string; text: string; title: string } {
  const { gate, active, session } = get(), lost = linkLost(), kind = gate ? gate[0] : null, why = gate ? gate[1] : ''
  const homing = session.homing, pose = session.start_pose || 'default'
  const shape = lost ? '⚠' : kind === 'pause' ? '❚❚' : kind === 'stop' ? '■' : kind === 'start' ? '○' : gate === undefined ? '…' : active ? '▶' : '●'
  const text = lost ? (gate === undefined ? 'CONNECTING' : 'LINK LOST') : kind === 'pause' ? `PAUSED${held()} · ${why}` : kind === 'stop' ? `STOPPED${held()} · ${why}`
    : kind === 'start' ? 'READY · ' + (homing || why.replace(/^at start pose.*/, `at '${pose}'`)) : homing ? 'RESETTING · ' + homing : active ? 'MOVING · ' + active.replace(/\.py$/, '') : 'IDLE'
  const title = lost ? (gate === undefined ? '' : 'LINK LOST: the robot stopped itself (no heartbeat for 0.5 s). Reconnecting… then hold RESET (R).')
    : kind === 'pause' ? `PAUSED${held()} (${why}): arms hold their pose. Hold Space to resume, hold R to cancel the task, hold E to end the session.`
    : kind === 'stop' ? `STOPPED${held()} (${why}): motion halted; the robot stays where it is. Hold RESET (R) 1 s to drive the arms to the start pose.`
    : kind === 'start' ? (homing ? `READY: ${homing}…` : /^at start pose/.test(why) ? `READY: the arms are at start pose '${pose}'. Hold Space 1 s to START.`
      : `READY (${why}): hold Space 1 s to START; it checks the arms are at start pose '${pose}' first. Hold R to drive them there.`)
    : homing ? `RESETTING: ${homing} '${pose}'. Space pauses it; it waits in START when it gets there.` : ''
  return { shape, text, title }
}

export function buttonTitle(m: Mode): string {
  const { gate, session } = get(), kind = gate ? gate[0] : null, pose = session.start_pose || 'default'
  return {
    pause: 'PAUSE: arms hold their pose (Space)', resume: 'Hold 1 s (or hold Space): the task carries on',
    start: `Hold 1 s (or hold Space): start; only with the arms at start pose '${pose}'`,
    reset: `Hold 1 s (or hold R): ${kind === 'pause' ? 'cancel the paused task, ' : ''}drive the arms to start pose '${pose}', then wait for START`,
    end: 'Hold 1 s (or hold E): stop all motion (latched), stop the voice loop, save the session', off: '',
  }[m]
}

/* Keys. Space works even with a button focused; typing in a field never moves the robot. */
const typing = (t: EventTarget | null) => {
  const el = t as HTMLElement | null
  return !!el && !(el as HTMLInputElement).readOnly && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName))
}
type KeyHandler = (k: string, e: KeyboardEvent) => boolean
const screenKeys: KeyHandler[] = []
/** Screens add their own keys; return true when the key was used. */
export function onKey(h: KeyHandler) { screenKeys.push(h); return () => { screenKeys.splice(screenKeys.indexOf(h), 1) } }

addEventListener('keydown', e => {
  if (e.code === 'Space') { if (typing(e.target)) return; e.preventDefault(); if (!e.repeat) press('A'); return }
  if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return
  const k = e.key.toLowerCase()
  if (k === 'r') { if (!e.repeat) press('B'); return }
  if (k === 'e') { if (!e.repeat) press('C'); return }
  if (k === 's') return go('Setup')
  if (k === 'o') return go('Operate')
  if (k === 'y') return go('System')
  for (const h of [...screenKeys].reverse()) if (h(k, e)) return
})
addEventListener('keyup', e => {
  if (typing(e.target)) return
  const k = e.key.toLowerCase()
  if (e.code === 'Space') { e.preventDefault(); cancelHold('A') } else if (k === 'r') cancelHold('B'); else if (k === 'e') cancelHold('C')
}, true)
