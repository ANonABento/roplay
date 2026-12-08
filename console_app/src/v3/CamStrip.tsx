/* The camera strip: head colour | head depth | the look's masks over its frame | left wrist | right wrist. Live tiles
   are the robot's JPEGs and depth, decoded and coloured here; the masks are drawn here from the label image. Frames
   come only while the strip is open (and the tab visible). */
import { useWant } from '../components/util'
import { LiveTile, LookPicture } from './Pictures'
import { setStrip, set3, use3 } from './store3'

export function CamStrip() {
  const strip = use3(s => s.strip)
  if (!strip) return <div className="strip3 closed"><button className="lt" onClick={() => setStrip(true)} title="Show the cameras">cameras ▴</button></div>
  return <OpenStrip />
}

function OpenStrip() {
  const R = use3(s => s.rig?.rates), look = use3(s => s.look)
  useWant(() => ({ cams: { head: R?.head_hz ?? 10, left: R?.wrist_hz ?? 5, right: R?.wrist_hz ?? 5 }, depth: R?.depth_hz ?? 5, zdepth: true }), [R])
  return <div className="strip3">
    <LiveTile cam="head" label="head colour" />
    <LiveTile cam="depth" label="head depth" />
    <div className="tile3" onClick={() => set3({ stage: 'segment' })} title="The look's masks, drawn here (click: the segment stage)">
      <LookPicture mode="masks" />
      <span className="tl">masks{look ? ` · ${look.stamp.slice(9, 11)}:${look.stamp.slice(11, 13)}` : ''}</span>
      {!look && <span className="none">no look</span>}
    </div>
    <LiveTile cam="left" label="left wrist" />
    <LiveTile cam="right" label="right wrist" />
    <button className="sclose" onClick={() => setStrip(false)} title="Hide the cameras (they stop sending)">▾</button>
  </div>
}
