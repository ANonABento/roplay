/* Navigation: the same 3D world with navigation's layers on (both LiDARs, the robot, the stations and the odometry
   trail as 'places'; 'map' waits for the vendor SLAM map) beside the drive panel (top-down obstacles, clearance per
   side, the hold-to-drive buttons, stations). The panel is v2's own: the same rules (rules.ts), the same commands. */
import { useEffect } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { Navigation } from '../components/Navigation'
import { WorldPane } from '../v3/WorldPane'
import { set3, use3, type LayerId } from '../v3/store3'
import { robotView } from '../robot3d'

const NAV_VIEW: { on: LayerId[]; off: LayerId[] } = { on: ['robot', 'lidar', 'places'], off: ['ghost', 'path', 'grips', 'std', 'lookpts'] }

export function NavPage() {
  const R = use3(s => s.rig?.rates)
  useEffect(() => {
    set3({ pageView: NAV_VIEW, stage: null })
    const t = setTimeout(() => robotView.viewFrom('top'), 1500)  // after the world's own home view (on the model's load)
    return () => { clearTimeout(t); set3({ pageView: null }) }
  }, [])
  return <div className="v3main nextnav">
    <div className="nrow">
      <PanelGroup direction="horizontal" autoSaveId="next-nav">
        <Panel id="world" order={0} defaultSize={58} minSize={30}><WorldPane /></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="drive" order={1} defaultSize={42} minSize={28}><div className="nconv"><Navigation rate={{ hz: R?.lidar_hz ?? 5, stride: R?.lidar_stride ?? 2 }} /></div></Panel>
      </PanelGroup>
    </div>
  </div>
}
