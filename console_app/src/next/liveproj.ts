/* The live projection, running: at most 5 times a second (on the live head colour / depth frames, or the scrubber's
   time in replay), the newest look's items into the live head camera (pose from the live joints, CAM, written by the
   3D world), checked against the live depth (project.ts). Results in LIVE (livestate.ts); the store's liveVer bumps
   so the camera strip, the plan pane and the world redraw. All here on the laptop: nothing new is asked of the Thor
   beyond the head depth the views already show (5 Hz, RZ16), and only while a look with items is on screen. */
import { feed } from '../feed'
import { get3, set3, use3 } from '../v3/store3'
import { CAM, LIVE } from './livestate'
import { liveItems } from './project'
import { headMoved } from './live'

let started = false, last = 0, timer = 0

export function computeLive(force = false) {
  const s = get3(), look = s.look, rig = s.rig
  const now = performance.now()
  if (!force && now - last < 190) { if (!timer) timer = window.setTimeout(() => { timer = 0; computeLive() }, 200); return }
  last = now
  const sc = look?.scene || null, H = rig?.cams.head
  if (!look || !sc?.items?.length || !H || !CAM.color) {
    if (LIVE.items.length || LIVE.look) { LIVE.items = []; LIVE.look = null; LIVE.ver++; set3({ liveVer: LIVE.ver }) }
    return
  }
  // the live depth, unless it is stale (> 1.5 s) or this is a replay (no live depth: the look's own frame stands in)
  const d = feed.cams.depth.depth, fresh = !s.replayAt && feed.fresh('depth', 1500) && d
  LIVE.items = liveItems(sc, CAM.color, CAM.depth, H.intrinsics, H.lens, H.size, fresh ? d : null, rig!.cams.depth.scale_m)
  LIVE.look = look.stamp; LIVE.at = now; LIVE.depthAt = fresh ? now : 0
  LIVE.headMoved = s.replayAt ? null : headMoved(look.joints || null, feed.armsNow())
  LIVE.ver++
  set3({ liveVer: LIVE.ver })
}

/** Start once: recompute on the live frames and when the look changes. */
export function startLive() {
  if (started) return
  started = true
  feed.subFrame(cam => { if (cam === 'depth' || cam === 'head') computeLive() })
  let lk: unknown = null
  use3.subscribe(s => { if (s.look !== lk) { lk = s.look; computeLive(true) } })
  setInterval(() => { if (document.visibilityState === 'visible') computeLive() }, 1000)  // the joints alone (no frames): the outline still follows the head
}
