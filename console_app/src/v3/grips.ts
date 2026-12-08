/* Grip candidates as arrows at the item: the planner's options (motion/stance.py pick_options names them
   "<arm>:side<tilt>[@<az>|@f<face>][^<lift mm>][~]" and "<arm>:top<a-d>[~]"), each one the planner dropped (its
   plan_notes), each the rehearsal tried and failed, and the one it held with (its logged grasp pose). Pure, tested in
   grips.test.ts. Frames: the scene's floor frame (base_link x / y; z up from the floor). */
import type { Pick, Scene } from './types'
import { itemCentre } from './items'

export interface GripName { arm: 'l' | 'r' | null; kind: 'side' | 'top'; tilt: number; az: number | null; face: number | null; lift_mm: number; top: number | null; rolled: boolean }
const RE = /^(?:([lr]):)?(?:side(\d+)(?:@(?:([+-]?\d+)|f(\d)))?(?:\^(\d+))?|top([a-d]))(~)?$/

export function parseGrip(name: string): GripName | null {
  const m = RE.exec((name || '').trim())
  if (!m) return null
  const [, arm, tilt, az, face, lift, top, rolled] = m
  return top ? { arm: (arm as 'l' | 'r') || null, kind: 'top', tilt: 90, az: null, face: null, lift_mm: 0, top: 'abcd'.indexOf(top), rolled: !!rolled }
    : { arm: (arm as 'l' | 'r') || null, kind: 'side', tilt: +tilt, az: az != null ? +az : null, face: face != null ? +face : null, lift_mm: lift ? +lift : 0, top: null, rolled: !!rolled }
}

const MOUNT: [number, number] = [0.09, 0.0]  // pick_options' mount_base: the shoulders' middle, base_link xy
const TOP_DEPTH = 0.03

/** Where the gripper comes from (unit approach, the way it moves) and the point it grasps at, for an item. */
export function gripPose(g: GripName, c: [number, number, number], height: number, yaw: number | null): { a: [number, number, number]; at: [number, number, number] } {
  if (g.kind === 'top') return { a: [0, 0, -1], at: [c[0], c[1], c[2] + Math.max(0, height / 2 - TOP_DEPTH)] }
  const bearing = Math.atan2(c[1] - MOUNT[1], c[0] - MOUNT[0])
  const h = g.face != null && yaw != null ? yaw + g.face * Math.PI / 2 : bearing + (g.az || 0) * Math.PI / 180
  const r = g.tilt * Math.PI / 180
  const dz = g.lift_mm / 1000  // "^7": 7 mm above the middle (a short item's raised side grip)
  return { a: [Math.cos(h) * Math.cos(r), Math.sin(h) * Math.cos(r), -Math.sin(r)], at: [c[0], c[1], c[2] + dz] }
}

export type GripStatus = 'chosen' | 'tried' | 'dropped'
export interface GripMark { name: string; status: GripStatus; why: string; a: [number, number, number]; at: [number, number, number] }

/** Every grip of the pick record that can be drawn: the one held (its logged pose when there), the rehearsal's failed
 *  tries, and the planner's dropped options (one mark per name: the first reason). */
export function gripMarks(pick: Pick | null, scene: Scene | null): GripMark[] {
  const sc = scene || pick?.scene || null
  const it = sc?.items?.find(i => i.name === pick?.item)
  if (!pick || !it) return []
  const c = itemCentre(it, sc), d = it.dims || [0.05, 0.05, 0.05]
  const height = it.shape === 'cylinder' ? d[1] : it.shape === 'sphere' ? 2 * d[0] : (d[2] ?? d[0])
  const yaw = it.shape === 'box' || !it.shape ? (it.yaw ?? 0) : null
  const out: GripMark[] = [], seen = new Set<string>()
  const push = (name: string, status: GripStatus, why: string) => {
    if (!name || seen.has(name)) return
    const g = parseGrip(name)
    if (!g) return
    seen.add(name)
    out.push({ name, status, why, ...gripPose(g, c, height, yaw) })
  }
  const R = pick.rehearsal, held = R.held
  const chosen = R.ok ? (R.grip || held?.grip || null) : null
  if (chosen && held?.grasp_tcp_base && held?.approach_base) {
    const a = held.approach_base, n = Math.hypot(a[0], a[1], a[2]) || 1, p = held.grasp_tcp_base
    out.push({ name: chosen, status: 'chosen', why: `held${held.gap_m != null ? ` · gap ${(held.gap_m * 1000).toFixed(0)} mm` : ''}`,
      a: [a[0] / n, a[1] / n, a[2] / n], at: [p[0], p[1], p[2] + FLOOR_TO_BASE] })
    seen.add(chosen)
  } else if (chosen) push(chosen, 'chosen', 'the grip the rehearsal passed with')
  for (const t of R.tries || []) if (t.grip && !t.ok) push(t.grip, 'tried', t.why || 'failed in the rehearsal')
  for (const n of R.notes || []) { const i = n.indexOf(': '); if (i > 0) push(n.slice(0, i), 'dropped', n.slice(i + 2)) }
  return out
}
/** base_link -> the floor frame (the grasp pose is logged in base_link). */
const FLOOR_TO_BASE = 0.040822
