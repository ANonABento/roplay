/* Navigation as world layers: the base's pose from odometry and the saved stations (odometry frame) placed in
   base_link, where the 3D world draws. The 'places' layer asks for odometry itself while it is on (the TF read costs
   the robot ~5 % of a core, so only then). The maths is pure (placesmath.ts, tested). */
import { feed } from '../lib/feed'
import { poseFrom, type Pose2 } from './placesmath'
export { stationsInBase, type Place } from './placesmath'

/** odom's pose in base_link (as the feed sends it) -> the base in odom, whatever the Odometry toggle says. */
export function odomRaw(): Pose2 | null {
  const o = feed.odom
  return o && o.q ? poseFrom(o.p, o.q) : null
}
