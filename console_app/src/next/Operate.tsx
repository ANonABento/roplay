/* Operate: the pipeline strip on top; the live 3D world with the items, the arm and the safety read-outs drawn in it
   (WorldHud), the conversation beside it; the camera strip under them. The split is kept per laptop (0 resets it). */
import { useEffect, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { onKey } from '../safety'
import { Conversation } from '../components/Conversation'
import { PipelineStrip } from '../v3/StageStrip'
import { WorldPane } from '../v3/WorldPane'
import { WorldHud } from '../v3/PlanPane'
import { CamStrip } from '../v3/CamStrip'
import { get3, setStrip } from '../v3/store3'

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
        <Panel id="world" order={0} defaultSize={70} minSize={40}><WorldPane hud={<WorldHud />} /></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="conv" order={1} defaultSize={30} minSize={18}><div className="nconv"><Conversation /></div></Panel>
      </PanelGroup>
    </div>
    <CamStrip />
  </div>
}
