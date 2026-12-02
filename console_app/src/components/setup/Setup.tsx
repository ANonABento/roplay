/* Setup: a side list of tabs over the Go live bar. Run: what the session is (scenario, persona,
   role). Robot: what must be true before it (preflight, start pose, brain, voice). */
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
import { Roles } from './Roles'
import { Pose } from './Pose'
import { Llm } from './Llm'
import { Audio } from './Audio'

const TABS: Record<Tab, () => JSX.Element> = { sc: Scenarios, per: Personas, role: Roles, pre: Preflight, pose: Pose, llm: Llm, audio: Audio }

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
    <div className="screen">
      <nav className="side" aria-label="Setup">
        <div className="sh lbl">Run</div>
        <Btn t="sc" label="Scenarios" n={s.scenarios.length} />
        <Btn t="per" label="Personas" n={s.personas.length} />
        <Btn t="role" label="Roles" n={s.roles.length} />
        <div className="sh lbl">Robot</div>
        <Btn t="pre" label="Preflight" n={nb ? nb + ' bad' : nw ? nw + ' warn' : 'ok'} cls={nb ? 'bad' : nw ? 'warn' : ''} />
        <Btn t="pose" label="Start pose" n={S.start_pose || '–'} />
        <Btn t="llm" label="LLM" n={({ local: 'local', edge: 'edge', echo: 'echo' } as any)[S.brain] || '–'} />
        <Btn t="audio" label="Voice & audio" n={S.volume != null ? S.volume + '%' : '–'} />
      </nav>
      <div className="setmain">
        <div className="stage"><Body /></div>
        <GoBar />
      </div>
    </div>
  )
}
