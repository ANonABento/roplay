/* Items as the plan pane shows them (a card each, an icon for its state) and the twin's scene against the eyes' (what
   changed going into the rehearsal). Pure, tested in items.test.ts. */
import type { ArmLive } from '../arm'
import type { LookMeta, Pick, Scene, SceneItem } from './types'

export type ItemState = 'seen' | 'chosen' | 'rehearsed' | 'picking' | 'held' | 'binned' | 'failed'
export interface ItemCard { name: string; kind: string; state: ItemState; why: string; box: number[] | null; colour: number[] | null; std: number[] | null }

/** Each item of the look, with what has happened to it: the pick record made from this look and the arm's hand. */
export function itemCards(look: LookMeta | null, pick: Pick | null, arm: ArmLive | null | undefined): ItemCard[] {
  if (!look?.scene?.items) return []
  const objs = new Map((look.objects || []).map(o => [o.oid, o]))
  const mine = pick && pick.look === look.stamp ? pick : null
  const hand = arm && arm.alive !== false ? arm.hand : null
  const act = hand?.activity || '', moving = !!arm?.tracking?.moving && !arm?.moving_stale
  return look.scene.items.map(it => {
    const o = objs.get(it.name)
    let state: ItemState = it.name === look.chosen ? 'chosen' : 'seen', why = state === 'chosen' ? `chosen for “${look.phrase ?? ''}”` : 'seen'
    if (mine && mine.item === it.name) {
      const R = mine.rehearsal, real = mine.real
      if (R.ok === false) { state = 'failed'; why = `rehearsal failed: ${R.why || '?'}` }
      else if (R.ok) { state = 'rehearsed'; why = `rehearsed${R.grip ? ' · ' + R.grip : ''}` }
      if (real) {
        if (real.ok === false) { state = 'failed'; why = `real: ${real.why || real.verdict || 'failed'}` }
        else if (real.drop?.ok) { state = 'binned'; why = `in the bin · ${real.drop.why || 'dropped'}` }
        else if (real.drop?.ok === false) { state = 'failed'; why = `drop: ${real.drop.why || 'failed'}` }
        else if (real.ok) { state = 'held'; why = real.why || 'held' }
      }
    }
    if (hand?.holding === it.name) { state = 'held'; why = `in the ${hand.holding_arm || ''} hand`.replace('  ', ' ') }
    else if (moving && act.endsWith(':' + it.name) && state !== 'binned' && state !== 'failed') {
      state = act.startsWith('discard') ? 'held' : 'picking'; why = act
    }
    return { name: it.name, kind: it.kind || o?.label || 'thing', state, why, box: o?.box2d || null, colour: o?.colour || it.rgba?.slice(0, 3).map(v => Math.round(v * 255)) || null, std: it.pose_std || null }
  })
}

export interface ItemDiff { name: string; change: 'added' | 'removed' | 'moved' | 'resized' | 'same'; moved_m: number; yaw_deg: number; size_pct: number }
/** The twin's items against the eyes' (or one twin scene against the one before): added, gone, moved (> 5 mm or 2°),
 *  resized (> 5 % in any dimension, e.g. the rehearsal's fail-safe inflation), else the same. */
export function sceneDiff(from: Scene | null, to: Scene | null, tol = { m: 0.005, deg: 2, pct: 5 }): ItemDiff[] {
  const A = new Map((from?.items || []).map(i => [i.name, i])), B = new Map((to?.items || []).map(i => [i.name, i]))
  const out: ItemDiff[] = []
  for (const [n, b] of B) {
    const a = A.get(n)
    if (!a) { out.push({ name: n, change: 'added', moved_m: 0, yaw_deg: 0, size_pct: 0 }); continue }
    const moved = Math.hypot(b.x - a.x, b.y - a.y), yaw = Math.abs(wrap((b.yaw || 0) - (a.yaw || 0))) * 180 / Math.PI
    const pct = Math.max(0, ...b.dims.map((v, k) => a.dims[k] ? Math.abs(v - a.dims[k]) / a.dims[k] * 100 : 0))
    out.push({ name: n, change: moved > tol.m || yaw > tol.deg ? 'moved' : pct > tol.pct ? 'resized' : 'same', moved_m: moved, yaw_deg: yaw, size_pct: pct })
  }
  for (const n of A.keys()) if (!B.has(n)) out.push({ name: n, change: 'removed', moved_m: 0, yaw_deg: 0, size_pct: 0 })
  return out
}
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))

/** An item's centre in the scene's floor frame (it stands on the table, or the bin floor). */
export function itemCentre(it: SceneItem, sc: Scene | null): [number, number, number] {
  const top = sc?.table?.height ?? 0, d = it.dims || [0.05, 0.05, 0.05]
  const h = it.shape === 'cylinder' ? d[1] : it.shape === 'sphere' ? 2 * d[0] : (d[2] ?? d[0])
  return [it.x, it.y, top + h / 2]
}
