/* The odometry maths of the places layer (the same as nav.ts's odomPose / toBase, without its live inputs). Pure. */

/** A quaternion (x y z w) as a row-major 3x3, flat. */
export function qmat(q: number[]): number[] {
  const [x, y, z, w] = q
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
}

export interface Pose2 { x: number; y: number; yaw: number; R: number[]; p: number[] }
/** odom's pose in base_link (p, q) -> the base in odom (x, y, yaw), keeping R, p for odom -> base_link. */
export function poseFrom(p: number[], q: number[]): Pose2 {
  const R = qmat(q)
  const x = -(R[0] * p[0] + R[3] * p[1] + R[6] * p[2]), y = -(R[1] * p[0] + R[4] * p[1] + R[7] * p[2])
  return { x, y, yaw: -Math.atan2(R[3], R[0]), R, p }
}

export interface Place { name: string; x: number; y: number; yaw: number; stale: boolean }
/** Stations (odom x, y, yaw) -> base_link; one saved before the robot last restarted (another boot) is stale. */
export function stationsInBase(st: Record<string, { x: number; y: number; yaw: number; boot?: string }>, o: Pose2, boot?: string): Place[] {
  return Object.entries(st).map(([name, s]) => {
    const x = o.R[0] * s.x + o.R[1] * s.y + o.p[0], y = o.R[3] * s.x + o.R[4] * s.y + o.p[1]
    return { name, x, y, yaw: s.yaw - o.yaw, stale: !!(s.boot && boot && s.boot !== boot) }
  })
}
