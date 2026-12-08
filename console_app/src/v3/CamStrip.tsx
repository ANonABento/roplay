/* The camera strip: the LIVE head colour with the look's items projected into it (where they were seen, checked against
   the live depth) | the LOOK's masks over the look's OWN frame (not the live one: labelled with its clock and age) | the
   live head depth | left wrist | right wrist. Live tiles are the robot's JPEGs and depth, decoded and coloured here; the
   masks are drawn here from the label image. Frames come only while the strip is open (and the tab visible). */
import { useState } from 'react'
import { useWant } from '../components/util'
import { LiveTile, LookPicture } from './Pictures'
import { setStrip, set3, use3 } from './store3'
import { Badge, drawLiveOutlines, LiveBadge, useLiveVer, useLookLabel } from '../next/Source'

export function CamStrip() {
  const strip = use3(s => s.strip)
  if (!strip) return <div className="strip3 closed"><button className="lt" onClick={() => setStrip(true)} title="Show the cameras">cameras ▴</button></div>
  return <OpenStrip />
}

function OpenStrip() {
  const R = use3(s => s.rig?.rates), look = use3(s => s.look), replay = use3(s => s.replayAt != null)
  const L = useLookLabel(), ver = useLiveVer()
  // the third tile: the head depth, or one of the head's stereo cameras (1920x1536, ~0.5 MB a frame: at the wrists' rate)
  const [third, setThird] = useState<'depth' | 'stereo_l' | 'stereo_r'>(() => { try { return (localStorage.getItem('v3:third') as 'depth') || 'depth' } catch { return 'depth' } })
  const cycle = () => { const n = third === 'depth' ? 'stereo_l' : third === 'stereo_l' ? 'stereo_r' : 'depth'; setThird(n); try { localStorage.setItem('v3:third', n) } catch { /* private */ } }
  useWant(() => replay ? {} : ({ cams: { head: R?.head_hz ?? 10, left: R?.wrist_hz ?? 5, right: R?.wrist_hz ?? 5, ...(third !== 'depth' ? { [third]: R?.wrist_hz ?? 2 } : {}) },
    depth: R?.depth_hz ?? 5, zdepth: true }), [R, replay, third])
  return <div className="strip3">
    {replay ? <div className="tile3"><LookPicture mode="color" names={false} /><span className="tsrc"><Badge L={L} short /></span><span className="tr num">replay: the look's frame</span></div>
      : <LiveTile cam="head" label="head colour" overlay={look ? drawLiveOutlines : undefined} ver={ver}
        badge={<LiveBadge text={look ? 'head · live + look outlines' : 'head · live'} title="The live head camera. Dashed: where the newest look saw each item, projected into this live view from the live joints; red = the live depth no longer finds it there (moved?)" />} />}
    <div className={'tile3 looktile ' + (L?.level || '')} onClick={() => set3({ stage: 'segment' })} title={(L?.title || '') + ' (click: the segment stage)'}>
      <LookPicture mode="masks" />
      <span className="tsrc"><Badge L={L} /></span>
      <span className="tr num">masks · look frame</span>
      {!look && <span className="none">no look</span>}
    </div>
    {replay ? <div className="tile3"><LookPicture mode="depth" /><span className="tsrc"><Badge L={L} short /></span><span className="tr num">look depth</span></div>
      : <LiveTile cam={third} label="head depth" onClick={cycle} badge={<LiveBadge text={third === 'depth' ? 'depth · live' : `stereo ${third === 'stereo_l' ? 'left' : 'right'} · live`}
        title="Live. Click: head depth -> stereo left -> stereo right (1920x1536, sent at the wrists' rate)" />} />}
    {replay ? <><div className="tile3"><span className="none">no live wrist in a replay</span></div><div className="tile3"><span className="none">no live wrist in a replay</span></div></>
      : <><LiveTile cam="left" label="left wrist" badge={<LiveBadge text="left wrist · live" />} /><LiveTile cam="right" label="right wrist" badge={<LiveBadge text="right wrist · live" />} /></>}
    <button className="sclose" onClick={() => setStrip(false)} title="Hide the cameras (they stop sending)">▾</button>
  </div>
}
