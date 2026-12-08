/* Runs (live console): every job's saved runs (a1, a4, b2, calib, ping_pong) with what the robot believed and did --
   v2's Plan pane, the arm's text rows at its top -- beside the eyes' looks, any of them (v2's Eyes view: marked.png,
   what was said and chosen, each item's label, the stage times). Operate shows the newest look and pick; this page is
   for the older ones. */
import { useEffect } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { Plan } from '../components/Plan'
import { EyesLook } from '../components/EyesLook'
import { Pane } from '../components/util'
import { world3 } from '../v3/world3d'

export function RunsPage() {
  useEffect(() => () => world3.refresh(), [])  // the Plan pane drew its run's scene in the shared 3D view: give it back
  return <div className="v3main nextruns">
    <div className="nrow">
      <PanelGroup direction="horizontal" autoSaveId="next-runs">
        <Panel id="plan" order={0} defaultSize={50} minSize={30}><div className="nconv"><Plan /></div></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="looks" order={1} defaultSize={50} minSize={30}><div className="nconv"><Pane id="p-looks" title="Eyes looks"><div className="pbody cams"><EyesLook /></div></Pane></div></Panel>
      </PanelGroup>
    </div>
  </div>
}
