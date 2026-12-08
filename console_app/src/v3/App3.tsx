/* Console v3: one live 3D world with layer toggles, the pipeline strip over it, the visual plan beside it, the cameras
   under it. The safety bar on top is v2's own (same buttons, keys, dead-man, speed pill, status). */
import { useEffect } from 'react'
import { useStore } from '../store'
import { HealthPill, SafetyButton, SpeedPill, StatePill, useBodyState } from '../components/TopBar'
import { SLOTS } from '../safety'
import { connectWorld, loadRig, use3 } from './store3'
import { PipelineStrip } from './StageStrip'
import { WorldPane } from './WorldPane'
import { PlanPane } from './PlanPane'
import { CamStrip } from './CamStrip'

function Top3() {
  useBodyState()
  const replay = useStore(s => s.replay), up = use3(s => s.worldUp)
  return <header className="top">
    {!replay && SLOTS.map(s => <SafetyButton key={s} slot={s} />)}
    {replay && <span className="rp-badge">REPLAY</span>}
    <span className="sep" />
    {!replay && <StatePill />}
    <span className="spacer" />
    {!replay && <SpeedPill />}
    <HealthPill />
    <span className={'v3tag' + (up ? '' : ' down')} title={up ? 'v3: the world is live' : 'v3: world socket reconnecting'}>v3</span>
    <a className="pill hit" href="/" title="The v2 console (Setup, Operate, System, Ramp)">v2</a>
  </header>
}

export function App3() {
  useEffect(() => { loadRig(); connectWorld() }, [])
  return <>
    <Top3 />
    <div className="v3main">
      <PipelineStrip />
      <div className="v3row">
        <WorldPane />
        <PlanPane />
      </div>
      <CamStrip />
    </div>
  </>
}
