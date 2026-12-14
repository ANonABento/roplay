import { useState } from 'react'
import { send } from '../../lib/link'
import { cancelHold, press } from '../../lib/safety'
import { goTo, useStore, type State } from '../../lib/store'
import { goMode, goScenario, usePicks } from '../../lib/picks'
import { FIX, preflight, rank, type Item } from '../../lib/status'

/** One button per fixable row. A RESET is a 1 s hold, like the top bar's. */
function fixFor(s: State, n: string, l: string, mode: string): null | { label: string; hold?: boolean; cmd?: any; off?: boolean; to?: string } {
  const S = s.setup.settings || {}, gate = s.gate
  if ((n === 'Motion gate' && gate && gate[0] === 'stop') || (n === 'Arms at start pose' && l !== 'ok' && (s.setup.poses || {})[S.start_pose])) return { label: 'Hold: RESET', hold: true }
  if (n === 'Start pose') return { label: 'Robot → Settings: start pose', to: 'robot/settings/start_pose' }
  const brain = mode === 'tools' ? 'edge' : S.brain
  if (n === 'Brain' && (brain === 'local' || brain === 'edge'))
    return s.setup.llm_job ? { label: `${s.setup.llm_job.action}ing…`, off: true } : { label: `Start ${brain === 'local' ? 'llama.cpp' : 'Edge-LLM'}`, cmd: { cmd: 'llm', action: 'start', brain } }
  return null
}

/** What to do about a row. The gate row's advice depends on why it is not ready. */
function fixText(n: string, v: string): string | undefined {
  if (n === 'Motion gate' && !/^stop/.test(v)) return /^open/.test(v) ? 'A task has the arms: wait for it to finish, or PAUSE (Space) and RESET.' : 'PAUSED: hold Space to resume, or hold R to RESET.'
  return FIX[n]
}

function Check({ s, it, mode }: { s: State; it: Item; mode: string }) {
  const [n, l, v] = it, f = l !== 'ok' ? fixFor(s, n, l, mode) : null
  const [holding, setHolding] = useState(false)
  const up = () => { setHolding(false); cancelHold('B') }
  return <div className={'ck ' + (l === 'ok' ? '' : l)}>
    <i className={'dot ' + l} /><b>{n}</b><span>{v}</span>
    {l !== 'ok' && fixText(n, v) && <em>{fixText(n, v)}</em>}
    {f && (f.hold
      ? <button className={'btn fixb pri hit' + (holding ? ' holding' : '')} onPointerUp={up} onPointerCancel={up} onPointerLeave={up}
        onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); setHolding(true); press('B') }}>{f.label}</button>
      : <button className="btn fixb hit" disabled={f.off} onClick={() => f.to ? goTo(f.to) : f.cmd && send(f.cmd)}>{f.label}</button>)}
  </div>
}

export function Preflight() {
  const s = useStore(), mode = goMode(goScenario(s, usePicks().go))
  const it = preflight(s, mode).sort((a, b) => rank[b[1]] - rank[a[1]])
  const nb = it.filter(x => x[1] === 'bad').length, nw = it.filter(x => x[1] === 'warn').length
  return (
    <section className="pane">
      <div className="ph"><h2>Preflight</h2><div className="tools"><span className="hint">{nb || nw ? `${nb} to fix · ${nw} to check` : 'all clear'}</span></div></div>
      <div className="stbody">{it.map(x => <Check key={x[0]} s={s} it={x} mode={mode} />)}</div>
      <div className="foot"><span className="hint">Live from the robot. Nothing here moves it, except a RESET you hold (it drives the arms to the start pose).</span></div>
    </section>
  )
}
