/* The pipeline strip: capture -> segment -> 3D -> fit -> twin -> rehearse -> replay, each a state and a time, from
   the world's files (the newest look, a look in flight, the newest pick record) and the arm's live status. Pure,
   tested in pipeline.test.ts. */
import type { ArmLive } from '../lib/arm'
import type { World } from './types'

export const STAGES = ['capture', 'segment', '3d', 'fit', 'twin', 'rehearse', 'replay'] as const
export type StageId = typeof STAGES[number]
export type StageState = 'pending' | 'running' | 'ok' | 'failed'
export interface StageRow { id: StageId; label: string; state: StageState; secs: number | null; detail: string }

export const LABEL: Record<StageId, string> = { capture: 'capture', segment: 'segment', '3d': '3D', fit: 'fit', twin: 'twin', rehearse: 'rehearse', replay: 'replay' }

const num = (v: unknown): number | null => typeof v === 'number' && isFinite(v) ? v : null
const add = (...v: (number | null | undefined)[]): number | null => { const x = v.filter((y): y is number => typeof y === 'number'); return x.length ? x.reduce((a, b) => a + b, 0) : null }

/** The stages now. `now` (s, the robot's clock) tells a look in flight from a stale looking.json. */
export function pipeline(w: World | null, arm: ArmLive | null | undefined): StageRow[] {
  const look = w?.look || null, looking = w?.looking || null, t = look?.times || {}
  const inFlight = !!looking && (!look || (looking.since ?? 0) > look.mtime)
  const pick = w?.pick && look && w.pick.look === look.stamp ? w.pick : null  // the pick made from this look
  const staleLook = !inFlight && !!look
  const row = (id: StageId, state: StageState, secs: number | null, detail: string): StageRow => ({ id, label: LABEL[id], state, secs, detail })
  const lookStage = (id: StageId, secs: number | null, what: string): StageRow =>
    inFlight ? row(id, id === 'capture' ? 'running' : 'pending', null, `looking for “${looking?.phrase ?? '?'}”`)
      : staleLook ? row(id, 'ok', secs, `${what} · look ${look!.stamp}`) : row(id, 'pending', null, 'no look yet')
  const out: StageRow[] = [
    lookStage('capture', num(t.capture), 'head colour + depth'),
    lookStage('segment', add(num(t.segment), num(t.find)), look?.chosen ? `masks · chose ${look.chosen}` : 'masks'),
    lookStage('3d', num(t.scene), 'depth -> points, table, regions'),
    lookStage('fit', num(t.fit), 'shapes fitted to each item\'s points'),
  ]
  const R = pick?.rehearsal, timing = R?.timing
  if (inFlight || !look) out.push(row('twin', 'pending', null, 'waits for the look'))
  else if (pick?.scene) out.push(row('twin', 'ok', num(timing?.plan_s), `${pick.scene.items?.length ?? 0} items in the twin · ${pick.name}`))
  else out.push(row('twin', 'pending', null, 'no rehearsal from this look yet'))
  if (!pick || inFlight) out.push(row('rehearse', 'pending', null, 'not rehearsed'))
  else out.push(row('rehearse', R?.ok ? 'ok' : R?.ok === false ? 'failed' : 'pending', num(timing?.rehearse_s) ?? num(R?.t_sim_s),
    `${R?.ok ? 'passed' : R?.ok === false ? 'failed: ' + (R?.why || '?') : '—'}${R?.grip ? ' · grip ' + R.grip : ''}`))
  const T = arm?.tracking, moving = !!T?.moving && arm?.alive !== false && !arm?.moving_stale
  const real = pick?.real
  if (!pick || inFlight || !R?.ok) out.push(row('replay', 'pending', null, 'the real arm replays a passed rehearsal'))
  else if (moving && !real) out.push(row('replay', 'running', null, `arm ${T?.class || 'moving'}${arm?.hand?.activity ? ' · ' + arm.hand.activity : ''}`))
  else if (real) {
    const ok = real.ok && real.drop?.ok !== false
    out.push(row('replay', moving ? 'running' : ok ? 'ok' : real.ok === false || real.drop?.ok === false ? 'failed' : 'running', null,
      `${real.verdict || (real.ok ? 'done' : 'failed')}${real.why ? ': ' + real.why : ''}${real.drop ? ` · drop ${real.drop.verdict || (real.drop.ok ? 'done' : 'failed')}` : ''}`))
  } else out.push(row('replay', 'pending', null, 'not run on the robot yet'))
  return out
}

/** The one stage to draw attention to: the first failed, else the running one, else the last ok. */
export function current(rows: StageRow[]): StageId | null {
  return (rows.find(r => r.state === 'failed') || rows.find(r => r.state === 'running') || [...rows].reverse().find(r => r.state === 'ok'))?.id ?? null
}

export const fmtSecs = (s: number | null): string => s == null ? '' : s < 1 ? `${Math.round(s * 1000)} ms` : s < 100 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`
