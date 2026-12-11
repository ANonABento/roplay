/* The drive pad as plain functions (no sockets, no DOM; drivelogic.test.ts): which buttons there are, the command a
   button sends, and the one line under them. The rules that allow or refuse a move are rules.ts (driveBlock,
   stepBlock, stationBlock), fed the live state by nav.ts; nothing here decides safety. */
import { DIRS } from './rules'

export const STEPS = [0.05, 0.1, 0.25] as const
export const PAD: readonly [dir: string, label: string, title: string][] = [
  ['ccw', '⟲', 'turn left 15°'], ['f', '▲', 'ahead'], ['cw', '⟳', 'turn right 15°'],
  ['l', '◀', 'sideways left'], ['b', '▼', 'back'], ['r', '▶', 'sideways right'],
]
/** One step of the base: `step` m along the direction, or the fixed turn (DIRS). */
export function driveCmd(d: string, step: number) {
  const v = DIRS[d]
  return { cmd: 'drive' as const, dx: v[0] * step, dy: v[1] * step, dyaw: v[2] }
}
export const stationCmd = (name: string) => ({ cmd: 'drive' as const, station: name })

export interface HintIn { driving: boolean; block: string | null; target: string | null; stationBlock: string | null; last: { what: string; why: string } | null; step: number }
/** The line beside the pad: why it won't move, what it is doing, or how to use it. */
export function driveHint(h: HintIn): { text: string; level: '' | 'bad' | 'go' } {
  if (h.driving) return { text: 'Driving… Space = PAUSE · the base also stops for obstacles itself', level: 'go' }
  if (h.block) return { text: h.block, level: 'bad' }
  if (h.target && h.stationBlock) return { text: `go to ${h.target}: ${h.stationBlock}`, level: 'bad' }
  if (h.last) return { text: `last: ${h.last.what} — ${h.last.why}`, level: '' }
  return { text: `Hold a button 1 s: one ${Math.round(h.step * 100)} cm step. The e-stop is the real stop.`, level: '' }
}
