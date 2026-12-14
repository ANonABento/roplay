/* Setup: the two choices a session is (the scenario: what the robot does; the persona: who it is) and the preflight
   (what must be true before it), with the Start session bar under them (the arm is picked on the bar). The rest --
   start pose, LLM, voice & audio -- is under Advanced: rarely changed. Same settings, same commands. */
import { useEffect, useState } from 'react'
import { prefs, useStore } from '../../lib/store'
import { goMode, goScenario, picks, usePicks, type Tab } from '../../lib/picks'
import { onKey } from '../../lib/safety'
import { preflight } from '../../lib/status'
import { useTick, useWant } from '../../ui/util'
import { GoBar } from './GoBar'
import { Preflight } from './Preflight'
import { Scenarios } from './Scenarios'
import { Personas } from './Personas'
import { Pose } from './Pose'
import { Llm } from './Llm'
import { Audio } from './Audio'

const TABS: Record<Tab, () => JSX.Element> = { sc: Scenarios, per: Personas, pre: Preflight, pose: Pose, llm: Llm, audio: Audio }
const ADVANCED: Tab[] = ['pose', 'llm', 'audio']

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
  const [adv, setAdv] = useState(() => prefs.get('setupadv', false))
  const more = adv || ADVANCED.includes(tab)  // a bar chip that opens an Advanced tab opens the list too
  return (
    <div className="screen setscreen">
      <div className="setrow">
      <nav className="side" aria-label="Setup">
        <div className="sh lbl">Session</div>
        <Btn t="sc" label="Scenario" n={s.scenarios.length} />
        <Btn t="per" label="Persona" n={s.personas.length} />
        <Btn t="pre" label="Preflight" n={nb ? nb + ' bad' : nw ? nw + ' warn' : 'ok'} cls={nb ? 'bad' : nw ? 'warn' : ''} />
        <button className="sh lbl adv" aria-expanded={more} onClick={() => { setAdv(!more); prefs.set('setupadv', !more); if (more && ADVANCED.includes(tab)) picks.tab('pre') }}
          title="Start pose, LLM, voice & audio: rarely changed">Advanced <span>{more ? '▾' : '▸'}</span></button>
        {more && <>
          <Btn t="pose" label="Start pose" n={S.start_pose || '–'} />
          <Btn t="llm" label="LLM" n={({ local: 'local', edge: 'edge', echo: 'echo' } as any)[S.brain] || '–'} />
          <Btn t="audio" label="Voice & audio" n={S.volume != null ? S.volume + '%' : '–'} />
        </>}
      </nav>
      <div className="stage"><Body /></div>
      </div>
      <GoBar />
    </div>
  )
}
