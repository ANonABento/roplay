/* Navigation as world layers: the base's pose from odometry and the saved stations (odometry frame) placed in
   base_link, where the 3D world draws. The 'places' layer asks for odometry itself while it is on (the TF read costs
   the robot ~5 % of a core, so only then). */
import { feed } from '../feed'
import { qmat, type OdomPose } from '../nav'

/** odom's pose in base_link (as the feed sends it) -> the base in odom, whatever the Odometry toggle says. */
export function odomRaw(): OdomPose | null {
  const o = feed.odom
  if (!o || !o.q) return null
  return poseFrom(o.p, o.q)
}
export function poseFrom(p: number[], q: number[]): OdomPose {
  const R = qmat(q)
  const x = -(R[0] * p[0] + R[3] * p[1] + R[6] * p[2]), y = -(R[1] * p[0] + R[4] * p[1] + R[7] * p[2])
  return { x, y, yaw: -Math.atan2(R[3], R[0]), R, p }
}

export interface Place { name: string; x: number; y: number; yaw: number; stale: boolean }
/** Stations (odom x, y, yaw) -> base_link; one saved before the robot last restarted (another boot) is stale. */
export function stationsInBase(st: Record<string, { x: number; y: number; yaw: number; boot?: string }>, o: OdomPose, boot?: string): Place[] {
  return Object.entries(st).map(([name, s]) => {
    const x = o.R[0] * s.x + o.R[1] * s.y + o.p[0], y = o.R[3] * s.x + o.R[4] * s.y + o.p[1]
    return { name, x, y, yaw: s.yaw - o.yaw, stale: !!(s.boot && boot && s.boot !== boot) }
  })
}
