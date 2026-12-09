/* The console: one app, one store, one robot-data socket, one safety link. Pages: Operate (the live 3D world with the
   items / arm / safety read-outs drawn in it, the conversation beside it, the pipeline and camera strips), Setup,
   Navigation, System, Ramp. The safety bar on top: the gate buttons, keys, dead-man, speed pill, status. */
import { lazy, Suspense, useEffect, useState } from 'react'
import { go, useStore, type Screen } from '../store'
import { onKey } from '../safety'
import { useSessionNav } from '../sessionNav'
import { HealthPill, SafetyButton, SessionTag, SpeedPill, StatePill, useBodyState } from '../components/TopBar'
import { SLOTS } from '../safety'
// pages away from Operate load when first opened (their own chunks: the first paint is Operate's)
const Setup = lazy(() => import('../components/setup/Setup').then(m => ({ default: m.Setup })))
const System = lazy(() => import('../components/System').then(m => ({ default: m.System })))
const Ramp = lazy(() => import('../components/Ramp').then(m => ({ default: m.Ramp })))
import { connectWorld, loadRig, use3 } from '../v3/store3'
import { Operate } from './Operate'
import { NavPage } from './NavPage'

let worldOn = false

function Keys({ onClose }: { onClose: () => void }) {
  const K = (k: string, t: string) => <><kbd>{k}</kbd><span>{t}</span></>
  return (
    <div className="keys" onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card" role="dialog" aria-label="Keyboard shortcuts"><h2>Keyboard shortcuts</h2><div className="kgrid">
        <span className="sec lbl">Safety (any screen)</span>
          {K('Space', 'Tap: PAUSE. Hold 1 s: GO (Ready) / START / RESUME')}{K('R', 'Hold 1 s: RESET to the start pose')}{K('E', 'Hold 1 s: END SESSION (tap: STOP while starting)')}
        <span className="sec lbl">Screens</span>
        {K('O / S / N / Y / D', 'Operate / Setup / Navigation / System / Ramp (the speed-ramp checklist)')}
        {K('H', 'Status list')}{K('?', 'This sheet')}{K('Esc', 'Close; let go of the picked stage')}
        <span className="sec lbl">Operate</span>
        {K('1–7', 'Pick a pipeline stage: capture, segment, 3D, fit, twin, rehearse, replay (the world shows it)')}{K('T', 'Conversation: chat / full trace')}{K('C', 'Show / hide the camera strip')}{K('I', 'Show / hide the items / arm / safety read-outs in the 3D view')}{K('0', 'Reset the layout')}
        <span className="sec lbl">Setup</span>{K('G', 'Start session (when none is running)')}{K('← →', 'Previous / next persona (Personas tab)')}
          <span className="sec lbl">System</span>{K('F', 'Follow logs')}{K('L', 'Log level: All, Warn+, Errors')}{K('X', 'Export logs')}
      </div></div>
    </div>
  )
}

function Top({ onKeys }: { onKeys: () => void }) {
  useBodyState()
  const screen = useStore(s => s.screen), up = use3(s => s.worldUp)
  const tab = (n: Screen, label: string, key: string, extra?: React.ReactNode) =>
    <button className={screen === n ? 'on' : ''} title={key} onClick={() => go(n)}>{label}{extra}</button>
  return <header className="top">
    {SLOTS.map(s => <SafetyButton key={s} slot={s} />)}
    <span className="sep" />
    <StatePill />
    <span className="spacer" />
    <SpeedPill />
    <HealthPill />
    <nav className="nav">{tab('Operate', 'Operate', 'O', <SessionTag />)}{tab('Setup', 'Setup', 'S')}{tab('Navigation', 'Navigation', 'N')}{tab('System', 'System', 'Y')}{tab('Ramp', 'Ramp', 'D: the speed-ramp checklist (stop tests per speed step), from the logs')}</nav>
    <span className={'v3tag' + (up ? '' : ' down')} title={up ? 'The world socket is live' : 'World socket reconnecting'}>next</span>
    <button className="ghost hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
  </header>
}

export function NextApp() {
  const screen = useStore(s => s.screen)
  const [keys, setKeys] = useState(false)
  useSessionNav()
  useEffect(() => { loadRig() }, [])
  // the world socket, once the console has said hello (the hello brings the gate)
  const hello = useStore(s => s.gate !== undefined)
  useEffect(() => { if (hello && !worldOn) { worldOn = true; connectWorld() } }, [hello])
  useEffect(() => onKey((k, e) => {
    if (e.key === '?') { setKeys(v => !v); return true }
    if (k === 'escape') { setKeys(false); return false }  // Esc also lets go of a stage (the pipeline strip's)
    if (k === 'd') { go('Ramp'); return true }
    if (k === 'n') { go('Navigation'); return true }
    return false
  }), [])
  const page = screen === 'Setup' ? <Setup /> : screen === 'System' ? <System /> : screen === 'Ramp' ? <Ramp /> : screen === 'Navigation' ? <NavPage /> : <Operate />
  return <>
    <Top onKeys={() => setKeys(v => !v)} />
    <Suspense fallback={<div className="v3main"><div className="wmsg">Loading…</div></div>}>{page}</Suspense>
    {keys && <Keys onClose={() => setKeys(false)} />}
  </>
}
