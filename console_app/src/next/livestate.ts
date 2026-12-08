/* Shared, mutable, per frame: the live head camera's poses (written by the 3D world each drawn frame, from the live
   joints) and the live projection's result (written by liveproj.ts, read by the world, the camera strip and the plan
   pane). Plain objects, not the store: they change every frame; the store gets a version bump when a result is new. */
import type { M4 } from '../v3/geom'
import type { LiveItem } from './project'

export const CAM = { color: null as M4 | null, depth: null as M4 | null, at: 0 }

export const LIVE = {
  ver: 0,
  look: null as string | null,   // the look the result is for
  items: [] as LiveItem[],
  at: 0,                          // performance.now() of the result
  depthAt: 0,                     // the depth frame it was checked against (performance.now() of its arrival), 0: none
  headMoved: null as number | null,  // rad: the head / waist joints moved since the look
}
export const liveOf = (name: string) => LIVE.items.find(x => x.name === name) || null
