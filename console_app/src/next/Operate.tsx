/* Operate: the pipeline strip on top; the live 3D world in the centre, the conversation beside it, the visual plan at
   the right; the camera strip under them. Column widths are fractions of the screen, kept per laptop (0 resets them). */
import { useEffect, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { onKey } from '../safety'
import { Conversation } from '../components/Conversation'
import { PipelineStrip } from '../v3/StageStrip'
import { WorldPane } from '../v3/WorldPane'
import { PlanPane } from '../v3/PlanPane'
import { CamStrip } from '../v3/CamStrip'
import { get3, setStrip } from '../v3/store3'

export const LAYOUT_ID = 'next-operate'

/** The three columns; `world` and the strips around it are the same on Replay. */
export function WorkArea({ id = LAYOUT_ID, top }: { id?: string; top?: React.ReactNode }) {
  const [gen, setGen] = useState(0)
  useEffect(() => onKey(k => {
    if (k === '0') { try { localStorage.removeItem('react-resizable-panels:' + id) } catch { /* private window */ } setGen(g => g + 1); return true }
    if (k === 'c') { setStrip(!get3().strip); return true }
    return false
  }), [id])
  return <div className="v3main nextop">
    {top}
    <PipelineStrip />
    <div className="nrow">
      <PanelGroup key={gen} direction="horizontal" autoSaveId={id}>
        <Panel id="world" order={0} defaultSize={51} minSize={30}><WorldPane /></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="conv" order={1} defaultSize={27} minSize={18}><div className="nconv"><Conversation /></div></Panel>
        <PanelResizeHandle className="ngutter" />
        <Panel id="plan" order={2} defaultSize={22} minSize={15}><PlanPane /></Panel>
      </PanelGroup>
    </div>
    <CamStrip />
  </div>
}

export function Operate() { return <WorkArea /> }
