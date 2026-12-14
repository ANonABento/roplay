/* Setup: the two choices a session is (the scenario: what the robot does; the persona: who it is) and the preflight
   (what must be true before it), with the Start session bar under them (the arm is picked on the bar). Start pose,
   LLM, voice & audio are on Robot -> Settings with every other setting (plan M2: all in one place). */
import { useEffect } from 'react'
import { goTo, useStore } from '../../lib/store'
import { goMode, goScenario, picks, usePicks, type Tab } from '../../lib/picks'
import { onKey } from '../../lib/safety'
import { preflight } from '../../lib/status'
import { useTick, useWant } from '../../ui/util'
import { GoBar } from './GoBar'
import { Preflight } from './Preflight'
import { Scenarios } from './Scenarios'
import { Personas } from './Personas'

const TABS: Record<Tab, () => JSX.Element> = { sc: Scenarios, per: Personas, pre: Preflight }

export function Setup() {
  const s = useStore(), tab = usePicks(p => p.tab)
  useTick(1000)
  useWant(() => ({ hz: 2 }), [])  // the arms vs the start pose (Preflight)
  useEffect(() => onKey((k, e) => {
    if (usePicks.getState().tab !== 'per' || !['arrowdown', 'arrowup', 'arrowleft', 'arrowright'].includes(k)) return false
    e.preventDefault()
    const P = useStore.getState().personas, i = P.findIndex(p => p.id === usePicks.getState().persona), n = P.length
    if (n) picks.persona(P[((i < 0 ? 0 : i + (k === 'arrowdown' || k === 'arrowright' ? 1 : -1)) + n) % n].id)
    return true
  }), [])
  const go = usePicks(p => p.go), it = preflight(s, goMode(goScenario(s, go))), nb = it.filter(x => x[1] === 'bad').length, nw = it.filter(x => x[1] === 'warn').length
  const Btn = ({ t, label, n, cls }: { t: Tab; label: string; n: React.ReactNode; cls?: string }) =>
    <button className={tab === t ? 'on' : ''} onClick={() => picks.tab(t)}>{label} <small className={cls}>{n}</small></button>
  const Body = TABS[tab] || Preflight
  return (
    <div className="screen setscreen">
      <div className="setrow">
      <nav className="side" aria-label="Setup">
        <div className="sh lbl">Session</div>
        <Btn t="sc" label="Scenario" n={s.scenarios.length} />
        <Btn t="per" label="Persona" n={s.personas.length} />
        <Btn t="pre" label="Preflight" n={nb ? nb + ' bad' : nw ? nw + ' warn' : 'ok'} cls={nb ? 'bad' : nw ? 'warn' : ''} />
        <button className="sh lbl adv" onClick={() => goTo('robot/settings')} title="Start pose, LLM, voice & audio and every other setting: Robot → Settings">
          Settings <span>→</span></button>
      </nav>
      <div className="stage"><Body /></div>
      </div>
      <GoBar />
    </div>
  )
}
