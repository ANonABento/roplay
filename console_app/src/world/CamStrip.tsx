/* The camera strip: the live head colour with the look's items projected into it (where they were seen, checked
   against the live depth), the left wrist, the right wrist. The robot's own JPEGs, decoded here. Frames come only
   while the strip is open (and the tab visible). The look's masks and its depth are in the stage cards (keys 1-4). */
import { useWant } from '../ui/util'
import { LiveTile } from './Pictures'
import { setStrip, use3 } from './store3'
import { drawLiveOutlines, LiveBadge, useLiveVer } from './Source'

export function CamStrip() {
  const strip = use3(s => s.strip)
  if (!strip) return <div className="strip3 closed"><button className="lt" onClick={() => setStrip(true)} title="Show the cameras (C)">cameras ▴</button></div>
  return <OpenStrip />
}

function OpenStrip() {
  const R = use3(s => s.rig?.rates), look = use3(s => s.look), ver = useLiveVer()
  useWant(() => ({ cams: { head: R?.head_hz ?? 10, left: R?.wrist_hz ?? 5, right: R?.wrist_hz ?? 5 } }), [R])
  return <div className="strip3">
    <LiveTile cam="head" label="head colour" overlay={look ? drawLiveOutlines : undefined} ver={ver}
      badge={<LiveBadge text="head" title="The live head camera. Dashed: where the newest look saw each item, projected into this live view from the live joints; red = the live depth no longer finds it there (moved?)" />} />
    <LiveTile cam="left" label="left wrist" badge={<LiveBadge text="left wrist" />} />
    <LiveTile cam="right" label="right wrist" badge={<LiveBadge text="right wrist" />} />
    <button className="sclose" onClick={() => setStrip(false)} title="Hide the cameras: they stop sending (C)">▾</button>
  </div>
}
