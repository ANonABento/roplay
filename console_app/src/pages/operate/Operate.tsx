/* Operate: the pipeline strip on top; the live 3D world (the read-outs and the minimap drawn in it) beside the
   conversation with the drive pad under it; the camera strip below. The split is kept per laptop (0 resets it). */
import { useEffect, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { onKey } from '../../lib/safety'
import { PipelineStrip } from '../../world/StageStrip'
import { WorldPane } from '../../world/WorldPane'
import { WorldHud } from '../../world/Hud'
import { CamStrip } from '../../world/CamStrip'
import { get3, setStrip } from '../../world/store3'
import { Conversation } from './Conversation'
import { DrivePad } from './DrivePad'
import { Minimap } from './Minimap'

export const LAYOUT_ID = 'console-operate'

export function Operate() {
  const [gen, setGen] = useState(0)
  useEffect(() => onKey(k => {
    if (k === '0') { try { localStorage.removeItem('react-resizable-panels:' + LAYOUT_ID) } catch { /* private window */ } setGen(g => g + 1); return true }
    if (k === 'c') { setStrip(!get3().strip); return true }
    return false
  }), [])
  return <div className="v3main nextop">
    <PipelineStrip />
    <div className="nrow">
      <PanelGroup key={gen} direction="horizontal" autoSaveId={LAYOUT_ID}>
        <Panel id="world" order={0} defaultSize={70} minSize={40}><WorldPane hud={<WorldHud />} corner={<Minimap />} /></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="conv" order={1} defaultSize={30} minSize={20}><div className="nconv"><Conversation /><DrivePad /></div></Panel>
      </PanelGroup>
    </div>
    <CamStrip />
  </div>
}
