/* The 3D world pane: the robot view in a box. What it shows follows the picked pipeline stage (world3d.STAGE_VIEW);
   one Layers menu holds the manual choices. Drag orbits, a double click goes back to the table view. Over it: the
   read-outs (top right), the picked stage's card and at most one badge (bottom left), a corner slot (bottom right:
   the minimap). What the robot sends follows what is on: joints always, the head depth only with a depth layer on
   (compressed, 5 Hz), the head colour with the camera / colour layers, the LiDARs with theirs. */
import { useEffect, useRef, useState } from 'react'
import { robotView } from '../lib/robot3d'
import { useStore } from '../lib/store'
import { feed } from '../lib/feed'
import { useTick, useWant } from '../ui/util'
import { use3, type LayerId } from './store3'
import { STAGE_VIEW, world3 } from './world3d'
import { StageCard } from './StageStrip'
import type { ColourMode } from './cloud'
import { Badge, useLiveVer, useLookLabel } from './Source'
import { LIVE } from './livestate'
import { startLive } from './liveproj'
import { worldBadge } from './live'
import { LayersMenu } from './LayersMenu'

export function WorldPane({ hud, corner }: { hud?: React.ReactNode; corner?: React.ReactNode } = {}) {
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model), rig = use3(s => s.rig), layers = use3(s => s.layers), colour = use3(s => s.colour), stage = use3(s => s.stage)
  const look = use3(s => s.look), strip = use3(s => s.strip)
  const [ready, setReady] = useState(false)
  useEffect(() => { robotView.mount(host.current); world3.start(); startLive(); return () => robotView.mount(null) }, [])
  const LL = useLookLabel()
  useLiveVer()
  useEffect(() => { if (model) robotView.load(model).then(() => { setReady(!!robotView.model); world3.home(); robotView.markDirty() }) }, [model])
  const view: { on: LayerId[]; off?: LayerId[]; colour?: ColourMode } | null = stage ? STAGE_VIEW[stage] : null
  const on = (l: LayerId) => view?.on.includes(l) ? true : view?.off?.includes(l) ? false : layers[l]
  const col: ColourMode = view?.colour || colour
  const R = rig?.rates
  useWant(() => ({
    hz: R?.q_hz ?? 30, odom: on('places'),
    depth: on('depth') ? R?.depth_hz ?? 5 : 0, zdepth: true,
    cams: (on('frustum') || (on('depth') && col === 'rgb')) ? { head: R?.head_hz ?? 10 } : {} as Record<string, number>,
    lidar: on('lidar') ? { hz: R?.lidar_hz ?? 5, stride: R?.lidar_stride ?? 2 } : undefined,
  }), [R, layers, stage, col, strip])
  useTick(500)
  const badge = worldBadge({ robotLive: !!feed.armsNow(), wantsDepth: on('depth'), depthFresh: feed.fresh('depth', 2500), look: LL, headMovedRad: LIVE.headMoved,
    showsLook: on('lookpts') || on('fitted') || on('std') || (on('depth') && col === 'items') })
  return <div className="world3" ref={host} onDoubleClick={() => world3.home()} title="" data-toast-dock>
    {!ready && <div className="wmsg">{model ? 'Loading the robot model…' : 'Waiting for the console…'}</div>}
    <div className="wtools" onPointerDown={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()}><LayersMenu forced={view} /></div>
    {hud}
    <div className="wfoot" onDoubleClick={e => e.stopPropagation()}>
      <StageCard />
      {badge && (badge.kind === 'look' ? <Badge L={LL} /> : <span className={'src3 look ' + badge.level} title={badge.title}>{badge.text}</span>)}
      {!look && !badge && <span className="src3 look fresh" title="The eyes have not looked yet in this session">no look yet</span>}
    </div>
    {corner && <div className="wcorner" onDoubleClick={e => e.stopPropagation()}>{corner}</div>}
  </div>
}
