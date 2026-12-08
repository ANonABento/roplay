/* Live projection, all on the laptop: the latest look's fitted items (3D, floor frame) projected into the LIVE head
   camera (its pose from the live joints, FK) -- where the items were seen, drawn over what the camera sees now -- and a
   simple check against the live depth: inside each item's outline, does the live depth still land on the item's
   surface (here), behind it (moved? -- the camera sees past where the item was), or in front of it (blocked: a hand,
   the arm)? Same camera conventions as v3/geom.ts. Pure, tested in project.test.ts. */
import { apply, inv, project, type M4, type V3 } from '../v3/geom'
import { itemCentre } from '../v3/items'
import type { Scene, SceneItem } from '../v3/types'

export const FLOOR_TO_BASE = 0.040822  // scene / look floor frame = base_link moved down by this

/** An item's outline points in the floor frame: a box's 8 corners, a cylinder's two rims (16 each), a sphere's 3 rings. */
export function itemPoints(it: SceneItem, sc: Scene | null): V3[] {
  const [cx, cy, cz] = itemCentre(it, sc), d = it.dims || [0.05, 0.05, 0.05], yaw = it.yaw || 0
  const c = Math.cos(yaw), s = Math.sin(yaw), out: V3[] = []
  const at = (x: number, y: number, z: number): V3 => [cx + c * x - s * y, cy + s * x + c * y, cz + z]
  if (it.shape === 'cylinder') {
    for (const z of [-d[1] / 2, d[1] / 2]) for (let k = 0; k < 16; k++) { const a = k / 16 * 2 * Math.PI; out.push(at(d[0] * Math.cos(a), d[0] * Math.sin(a), z)) }
  } else if (it.shape === 'sphere') {
    const r = d[0]
    for (let k = 0; k < 16; k++) {
      const a = k / 16 * 2 * Math.PI
      out.push(at(r * Math.cos(a), r * Math.sin(a), 0), at(r * Math.cos(a), 0, r * Math.sin(a)), at(0, r * Math.cos(a), r * Math.sin(a)))
    }
  } else {
    const [hx, hy, hz] = [d[0] / 2, (d[1] ?? d[0]) / 2, (d[2] ?? d[0]) / 2]
    for (const x of [-hx, hx]) for (const y of [-hy, hy]) for (const z of [-hz, hz]) out.push(at(x, y, z))
  }
  return out
}

/** floor frame -> base_link */
export const floorToBase = (p: V3): V3 => [p[0], p[1], p[2] - FLOOR_TO_BASE]

/** Convex hull (monotone chain), counter-clockwise in image coordinates. */
export function convexHull(pts: [number, number][]): [number, number][] {
  const P = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (P.length < 3) return P
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lo: [number, number][] = [], hi: [number, number][] = []
  for (const p of P) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p) }
  for (let i = P.length - 1; i >= 0; i--) { const p = P[i]; while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p) }
  return lo.slice(0, -1).concat(hi.slice(0, -1))
}

export function inPoly(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j]
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

export interface Projected {
  hull: [number, number][]       // the outline in the image (pixels of the given K), [] when it isn't in front
  box: [number, number, number, number] | null  // its bounds, clipped to the image
  zmin: number; zmax: number     // the item's depth range along the camera's z (m)
  inView: number                 // fraction of its outline points inside the image (0: out of view)
}

/** Points (base_link) into a camera at pose T (camera -> base_link) with intrinsics K, lens, image size. */
export function projectPoints(pts: V3[], T: M4, K: number[], lens: number[] | null | undefined, size: [number, number]): Projected {
  const Ti = inv(T), px: [number, number][] = []
  let zmin = Infinity, zmax = -Infinity, inside = 0
  for (const p of pts) {
    const c = apply(Ti, p)
    zmin = Math.min(zmin, c[2]); zmax = Math.max(zmax, c[2])
    const uv = project(p, T, K, lens)
    if (!uv) continue
    px.push(uv)
    if (uv[0] >= 0 && uv[1] >= 0 && uv[0] < size[0] && uv[1] < size[1]) inside++
  }
  if (px.length < pts.length) return { hull: [], box: null, zmin, zmax, inView: 0 }  // partly behind the camera: skip
  const hull = convexHull(px)
  const xs = hull.map(p => p[0]), ys = hull.map(p => p[1])
  const box: [number, number, number, number] = [Math.max(0, Math.min(...xs)), Math.max(0, Math.min(...ys)), Math.min(size[0], Math.max(...xs)), Math.min(size[1], Math.max(...ys))]
  const vis = box[2] > box[0] && box[3] > box[1]
  return { hull, box: vis ? box : null, zmin, zmax, inView: pts.length ? inside / pts.length : 0 }
}

export type LiveStatus = 'here' | 'moved?' | 'blocked' | 'out of view' | 'no depth'
export interface DepthCheck { status: LiveStatus; n: number; match: number; far: number; near: number }

/** The live depth inside an item's outline against where the item was: each sampled pixel is on the item (its z within
 *  the item's range ± tol), behind it (farther: the item is gone from there) or in front (nearer: something covers it).
 *  `proj` must be in the depth image's pixels (its K). `scale` turns the depth's units into metres. */
export function depthCheck(proj: Projected, depth: { w: number; h: number; data: ArrayLike<number> }, scale: number, tol = 0.03, maxSamples = 600): DepthCheck {
  const none = (status: LiveStatus): DepthCheck => ({ status, n: 0, match: 0, far: 0, near: 0 })
  if (!proj.box || proj.inView < 0.5) return none('out of view')
  const [x0, y0, x1, y1] = proj.box.map(Math.round), area = Math.max(1, (x1 - x0) * (y1 - y0))
  const step = Math.max(1, Math.floor(Math.sqrt(area / maxSamples)))
  let n = 0, match = 0, far = 0, near = 0
  for (let y = y0; y < Math.min(y1, depth.h); y += step) for (let x = x0; x < Math.min(x1, depth.w); x += step) {
    if (!inPoly(x + 0.5, y + 0.5, proj.hull)) continue
    const v = depth.data[y * depth.w + x]
    if (!v) continue
    const z = v * scale
    n++
    if (z > proj.zmax + tol) far++
    else if (z < proj.zmin - tol) near++
    else match++
  }
  if (n < 6) return { status: 'no depth', n, match, far, near }
  const status: LiveStatus = match >= 0.4 * n ? 'here' : far >= near ? 'moved?' : 'blocked'
  return { status, n, match, far, near }
}

/** K for an image taken every s-th pixel. */
export const scaleK = (K: number[], s: number) => [K[0] / s, K[1] / s, K[2] / s, K[3] / s]

export interface LiveItem { name: string; colour: Projected; check: DepthCheck }
/** Every item of a look's scene: its outline in the live colour image and its check against the live depth.
 *  Tcol / Tdep: the live colour / depth camera poses in base_link (FK of the live joints, with the head calibration). */
export function liveItems(sc: Scene | null, Tcol: M4, Tdep: M4 | null, K: number[], lens: number[] | null | undefined, size: [number, number],
  depth: { w: number; h: number; data: ArrayLike<number> } | null, scale: number): LiveItem[] {
  return (sc?.items || []).map(it => {
    const pts = itemPoints(it, sc).map(floorToBase)
    const colour = projectPoints(pts, Tcol, K, lens, size)
    let check: DepthCheck = { status: colour.box && colour.inView >= 0.5 ? 'no depth' : 'out of view', n: 0, match: 0, far: 0, near: 0 }
    if (depth && Tdep && check.status === 'no depth') {
      const s = size[0] / depth.w
      const pd = projectPoints(pts, Tdep, scaleK(K, s), lens, [depth.w, depth.h])
      const tol = 0.03 + Math.min(0.03, 2 * (it.pose_std?.[0] || 0))
      check = depthCheck(pd, depth, scale, tol)
    }
    return { name: it.name, colour, check }
  })
}
