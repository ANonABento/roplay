/* The camera maths of the eyes, redone here so the laptop unprojects depth itself (the GPU does the per-point part
   in world3d.ts's shader; these give it the rays and poses). Same conventions as roplay/perception/camera.py and
   eyes/selfcal.py: optical frame x right, y down, z ahead; quaternions x y z w; lens k1 k2 p1 p2 k3 (OpenCV);
   a pose correction is a rotation vector in degrees and a shift in mm applied on the right (T @ dT). The head
   depth is registered to the colour camera: read with the colour camera's intrinsics and lens, on its raw pose
   with the depth correction on top. Tested against the Python (fixtures.json) in geom.test.ts. */

export type M4 = number[][]  // row-major 4x4
export type V3 = [number, number, number]

export const I4 = (): M4 => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

export function quatMat(q: number[]): number[][] {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1, x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
}

/** Rotation vector (rad) -> matrix (Rodrigues). */
export function rotvec(w: number[]): number[][] {
  const th = Math.hypot(w[0], w[1], w[2])
  if (th < 1e-12) return [[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]]
  const k = w.map(v => v / th), s = Math.sin(th), c = 1 - Math.cos(th)
  const K = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]
  const KK = mul3(K, K)
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + c * KK[i][j]))
}
function mul3(a: number[][], b: number[][]): number[][] {
  return [0, 1, 2].map(i => [0, 1, 2].map(j => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]))
}

export function m4(R: number[][], t: number[]): M4 {
  return [[R[0][0], R[0][1], R[0][2], t[0]], [R[1][0], R[1][1], R[1][2], t[1]], [R[2][0], R[2][1], R[2][2], t[2]], [0, 0, 0, 1]]
}
export function mul(a: M4, b: M4): M4 {
  return [0, 1, 2, 3].map(i => [0, 1, 2, 3].map(j => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j]))
}
/** Inverse of a rigid transform. */
export function inv(a: M4): M4 {
  const Rt = [0, 1, 2].map(i => [0, 1, 2].map(j => a[j][i]))
  const t = [0, 1, 2].map(i => -(Rt[i][0] * a[0][3] + Rt[i][1] * a[1][3] + Rt[i][2] * a[2][3]))
  return m4(Rt, t)
}
export const apply = (a: M4, p: number[]): V3 => [0, 1, 2].map(i => a[i][0] * p[0] + a[i][1] * p[1] + a[i][2] * p[2] + a[i][3]) as V3

/** A camera pose correction (eyes/selfcal.correction): dT with the rotation vector in degrees and the shift in mm. */
export function correction(c?: { t_mm?: number[] | null; r_deg?: number[] | null } | null): M4 {
  const r = (c?.r_deg || [0, 0, 0]).map(v => v * Math.PI / 180), t = (c?.t_mm || [0, 0, 0]).map(v => v / 1000)
  return m4(rotvec(r), t)
}

/** The registered depth's pose from the colour camera's (corrected) pose T: T @ inv(colour corr) @ depth corr. */
export function depthPose(T: M4, colorCorr?: { t_mm?: number[] | null; r_deg?: number[] | null } | null,
  depthCorr?: { t_mm?: number[] | null; r_deg?: number[] | null } | null): M4 {
  return mul(mul(T, inv(correction(colorCorr))), correction(depthCorr))
}

/** A mount (the camera's pose in its link: t, q xyzw) as a 4x4. */
export const mountMat = (t: number[], q: number[]): M4 => m4(quatMat(q), t)

export function distort(x: number, y: number, k?: number[] | null): [number, number] {
  if (!k || !k.some(v => v)) return [x, y]
  const [k1, k2, p1, p2, k3] = [...k, 0, 0, 0, 0, 0].slice(0, 5)
  const r2 = x * x + y * y, rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
  return [x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y]
}
/** Inverse of distort: fixed-point iteration, as the eyes (and OpenCV's undistortPoints) do. */
export function undistort(xd: number, yd: number, k?: number[] | null, iters = 20): [number, number] {
  if (!k || !k.some(v => v)) return [xd, yd]
  let x = xd, y = yd
  for (let i = 0; i < iters; i++) { const [dx, dy] = distort(x, y, k); x += xd - dx; y += yd - dy }
  return [x, y]
}

/** Intrinsics for an image taken every `s`-th pixel (feed.py halves the head depth: pixel i -> s*i). */
export const strideK = (K: number[], s: number): number[] => [K[0] / s, K[1] / s, K[2] / s, K[3] / s]

/** Every pixel's undistorted ray (x/z, y/z), row-major: the GPU multiplies it by the depth. Kept per grid. */
const rayCache = new Map<string, Float32Array>()
export function rays(w: number, h: number, K: number[], lens?: number[] | null): Float32Array {
  const key = [w, h, ...K, ...(lens || [])].join(',')
  const hit = rayCache.get(key)
  if (hit) return hit
  const out = new Float32Array(w * h * 2), [fx, fy, cx, cy] = K
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const [x, y] = undistort((u - cx) / fx, (v - cy) / fy, lens, 8)
    const i = (v * w + u) * 2
    out[i] = x; out[i + 1] = y
  }
  if (rayCache.size > 6) rayCache.clear()
  rayCache.set(key, out)
  return out
}

/** One pixel with depth z (m) -> the point in T's frame (what the shader does for every pixel). */
export function unproject(u: number, v: number, z: number, K: number[], lens: number[] | null | undefined, T: M4): V3 {
  const [x, y] = undistort((u - K[2]) / K[0], (v - K[3]) / K[1], lens)
  return apply(T, [x * z, y * z, z])
}

/** A point in T's frame -> its pixel in the camera (T: camera -> that frame), or null behind the camera. */
export function project(p: number[], T: M4, K: number[], lens?: number[] | null): [number, number] | null {
  const c = apply(inv(T), p)
  if (c[2] <= 1e-6) return null
  const [x, y] = distort(c[0] / c[2], c[1] / c[2], lens)
  return [K[0] * x + K[2], K[1] * y + K[3]]
}

/** Row-major 4x4 -> three.js's column-major elements. */
export const colMajor = (a: M4): number[] => [0, 1, 2, 3].flatMap(j => [a[0][j], a[1][j], a[2][j], a[3][j]])
export const fromColMajor = (e: ArrayLike<number>): M4 => [0, 1, 2, 3].map(i => [e[i], e[4 + i], e[8 + i], e[12 + i]])
