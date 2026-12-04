/* Setup: a side list of tabs beside the open tab, the Go live bar under both (the page's full width). Run: the two choices a session is (the scenario:
   what the robot does; the persona: who it is), the arm is picked on the bar. Robot: what must be
   true before it (preflight, start pose, brain, voice). */
import { useEffect } from 'react'
import { useStore } from '../../store'
import { goMode, goScenario, picks, usePicks, type Tab } from '../../picks'
import { onKey } from '../../safety'
import { preflight } from '../../status'
import { useTick, useWant } from '../util'
import { GoBar } from './GoBar'
import { Preflight } from './Preflight'
import { Scenarios } from './Scenarios'
import { Personas } from './Personas'
import { Pose } from './Pose'
import { Llm } from './Llm'
import { Audio } from './Audio'

const TABS: Record<Tab, () => JSX.Element> = { sc: Scenarios, per: Personas, pre: Preflight, pose: Pose, llm: Llm, audio: Audio }

export function Setup() {
  const s = useStore(), tab = usePicks(p => p.tab)
  useTick(1000)
  useWant(() => ({ hz: tab === 'pose' ? 15 : 2 }), [tab])  // the arms vs the start pose (and the pose view)
  useEffect(() => onKey((k, e) => {
    if (usePicks.getState().tab !== 'per' || !['arrowdown', 'arrowup', 'arrowleft', 'arrowright'].includes(k)) return false
    e.preventDefault()
    const P = useStore.getState().personas, i = P.findIndex(p => p.id === usePicks.getState().persona), n = P.length
    if (n) picks.persona(P[((i < 0 ? 0 : i + (k === 'arrowdown' || k === 'arrowright' ? 1 : -1)) + n) % n].id)
    return true
  }), [])
  const go = usePicks(p => p.go), it = preflight(s, goMode(goScenario(s, go))), nb = it.filter(x => x[1] === 'bad').length, nw = it.filter(x => x[1] === 'warn').length
  const S = s.setup.settings || {}
  const Btn = ({ t, label, n, cls }: { t: Tab; label: string; n: React.ReactNode; cls?: string }) =>
    <button className={tab === t ? 'on' : ''} onClick={() => picks.tab(t)}>{label} <small className={cls}>{n}</small></button>
  const Body = TABS[tab] || Preflight
  return (
    <div className="screen setscreen">
      <div className="setrow">
      <nav className="side" aria-label="Setup">
        <div className="sh lbl">Run</div>
        <Btn t="sc" label="Scenario" n={s.scenarios.length} />
        <Btn t="per" label="Persona" n={s.personas.length} />
        <div className="sh lbl">Robot</div>
        <Btn t="pre" label="Preflight" n={nb ? nb + ' bad' : nw ? nw + ' warn' : 'ok'} cls={nb ? 'bad' : nw ? 'warn' : ''} />
        <Btn t="pose" label="Start pose" n={S.start_pose || '–'} />
        <Btn t="llm" label="LLM" n={({ local: 'local', edge: 'edge', echo: 'echo' } as any)[S.brain] || '–'} />
        <Btn t="audio" label="Voice & audio" n={S.volume != null ? S.volume + '%' : '–'} />
      </nav>
      <div className="stage"><Body /></div>
      </div>
      <GoBar />
    </div>
  )
}
