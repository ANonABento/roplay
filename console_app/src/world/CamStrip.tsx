/* The camera strip: the live head colour with the look's items projected into it (where they were seen, checked
   against the live depth), the left wrist, the right wrist. The robot's own JPEGs, decoded here. Frames come only
   while the strip is open (and the tab visible), and only for the cameras the Live layout shows (`cams`, M8: talk and
   gesture show the head, pick all three -- a camera not shown is not asked for). The look's masks and its depth are in
   the stage cards (keys 1-4). */
import { useWant } from '../ui/util'
import { LiveTile } from './Pictures'
import { setStrip, use3 } from './store3'
import { drawLiveOutlines, LiveBadge, useLiveVer } from './Source'
import type { CamId } from '../lib/layouts'

const ALL: CamId[] = ['head', 'left', 'right']

export function CamStrip({ cams = ALL }: { cams?: CamId[] }) {
  const strip = use3(s => s.strip)
  if (!strip) return <div className="strip3 closed"><button className="lt" onClick={() => setStrip(true)} title="Show the cameras (C)">cameras ▴</button></div>
  return <OpenStrip cams={cams} />
}

function OpenStrip({ cams }: { cams: CamId[] }) {
  const R = use3(s => s.rig?.rates), look = use3(s => s.look), ver = useLiveVer()
  const hz: Record<CamId, number> = { head: R?.head_hz ?? 10, left: R?.wrist_hz ?? 5, right: R?.wrist_hz ?? 5 }
  useWant(() => ({ cams: Object.fromEntries(cams.map(c => [c, hz[c]])) }), [R, cams.join()])
  const on = (c: CamId) => cams.includes(c)
  return <div className="strip3" data-cams={cams.join(',')}>
    {on('head') ? <LiveTile cam="head" label="head colour" overlay={look ? drawLiveOutlines : undefined} ver={ver}
      badge={<LiveBadge text="head" title="The live head camera. Dashed: where the newest look saw each item, projected into this live view from the live joints; red = the live depth no longer finds it there (moved?)" />} /> : <Off cam="head" />}
    {on('left') ? <LiveTile cam="left" label="left wrist" badge={<LiveBadge text="left wrist" />} /> : <Off cam="left wrist" />}
    {on('right') ? <LiveTile cam="right" label="right wrist" badge={<LiveBadge text="right wrist" />} /> : <Off cam="right wrist" />}
    <button className="sclose" onClick={() => setStrip(false)} title="Hide the cameras: they stop sending (C)">▾</button>
  </div>
}

/** A camera this layout does not show: says so (the robot is not sending it), never a black tile that looks broken. */
function Off({ cam }: { cam: string }) {
  return <div className="tile3" title={`The ${cam} camera is not shown in this layout, so the robot does not send it (the Pick layout shows all three)`}>
    <span className="lv-camoff">{cam}: not sent in this layout</span></div>
}
