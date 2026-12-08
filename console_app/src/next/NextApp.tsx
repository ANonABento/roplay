/* The merged console ("next"): one app, one store, one robot-data socket, one safety link. Pages: Operate (the live 3D
   world, the conversation, the plan, the pipeline and camera strips), Setup, Navigation, System, Ramp; on a replay
   server: Replay (the same world + conversation + plan driven by a recorded session, a time scrubber), Details (the
   saved runs' tables) and Ramp. The safety bar on top is v2's own components (same buttons, keys, dead-man, speed
   pill, status with the pedal and Base rows). */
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
const ReplayDetails = lazy(() => import('../components/Replay').then(m => ({ default: m.Replay })))
import { connectWorld, loadRig, use3 } from '../v3/store3'
import { Operate } from './Operate'
import { NavPage } from './NavPage'
import { ReplayPage } from './ReplayPage'
const RunsPage = lazy(() => import('./RunsPage').then(m => ({ default: m.RunsPage })))

let worldOn = false

function Keys({ onClose, replay }: { onClose: () => void; replay: boolean }) {
  const K = (k: string, t: string) => <><kbd>{k}</kbd><span>{t}</span></>
  return (
    <div className="keys" onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card" role="dialog" aria-label="Keyboard shortcuts"><h2>Keyboard shortcuts</h2><div className="g">
        {!replay && <><span className="sec lbl">Safety (any screen)</span>
          {K('Space', 'Tap: PAUSE. Hold 1 s: GO (Ready) / START / RESUME')}{K('R', 'Hold 1 s: RESET to the start pose')}{K('E', 'Hold 1 s: END SESSION (tap: STOP while starting)')}</>}
        <span className="sec lbl">Screens</span>
        {replay ? K('O / D', 'Replay / Ramp (robot-day checklist)') : K('O / S / N / U / Y / D', 'Operate / Setup / Navigation / Runs (saved runs, any look) / System / Ramp (robot-day checklist)')}
        {K('H', 'Status list')}{K('?', 'This sheet')}{K('Esc', 'Close; let go of the picked stage')}
        <span className="sec lbl">Operate</span>
        {K('1–7', 'Pick a pipeline stage: capture, segment, 3D, fit, twin, rehearse, replay (the world shows it)')}{K('T', 'Conversation: chat / full trace')}{K('C', 'Show / hide the camera strip')}{K('0', 'Reset the layout')}
        {replay && <><span className="sec lbl">Replay</span>{K('← →', 'Step 5 s (Shift: to the previous / next event)')}{K('P', 'Play / pause')}</>}
        {!replay && <><span className="sec lbl">Setup</span>{K('G', 'Start session (when none is running)')}{K('← →', 'Previous / next persona (Personas tab)')}
          <span className="sec lbl">System</span>{K('F', 'Follow logs')}{K('L', 'Log level: All, Warn+, Errors')}{K('X', 'Export logs')}</>}
      </div></div>
    </div>
  )
}

function Top({ onKeys }: { onKeys: () => void }) {
  useBodyState()
  const screen = useStore(s => s.screen), replay = useStore(s => s.replay), lost = useStore(s => s.lost), up = use3(s => s.worldUp)
  const tab = (n: Screen, label: string, key: string, extra?: React.ReactNode) =>
    <button className={screen === n ? 'on' : ''} title={key} onClick={() => go(n)}>{label}{extra}</button>
  if (replay) return <header className="top">
    <span className="rp-badge">REPLAY</span>
    <span className="hint">no robot · read-only · <span className="mono">{replay}</span></span>
    <span className="spacer" />
    <nav className="nav">{tab('Operate', 'Replay', 'O: a recorded session in the world, conversation and plan views, with a time scrubber')}
      {tab('Replay', 'Details', 'The saved runs as tables: rehearsal, clearance, real run, safety receipt, logs')}{tab('Ramp', 'Ramp', 'D: the robot day\'s ramp checklist, from the logs')}</nav>
    {lost && <span className="pill health bad" title="The replay server isn't answering"><span className="dot bad" /><span className="tx">server gone</span></span>}
    <button className="ghost hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
  </header>
  return <header className="top">
    {SLOTS.map(s => <SafetyButton key={s} slot={s} />)}
    <span className="sep" />
    <StatePill />
    <span className="spacer" />
    <SpeedPill />
    <HealthPill />
    <nav className="nav">{tab('Operate', 'Operate', 'O', <SessionTag />)}{tab('Setup', 'Setup', 'S')}{tab('Navigation', 'Navigation', 'N')}{tab('Runs', 'Runs', 'U: every job\'s saved runs and the eyes\' looks, any of them')}{tab('System', 'System', 'Y')}{tab('Ramp', 'Ramp', 'D: the robot-day checklist, from the logs')}</nav>
    <span className={'v3tag' + (up ? '' : ' down')} title={up ? 'The world socket is live' : 'World socket reconnecting'}>next</span>
    <button className="ghost hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
  </header>
}

export function NextApp() {
  const screen = useStore(s => s.screen), replay = useStore(s => s.replay)
  const [keys, setKeys] = useState(false)
  useSessionNav()
  useEffect(() => { loadRig() }, [])
  // the world socket: live only (a replay's world is the scrubber's, ReplayPage); the hello (it brings the gate) says which
  const hello = useStore(s => s.gate !== undefined)
  useEffect(() => { if (hello && !replay && !worldOn) { worldOn = true; connectWorld() } }, [hello, replay])
  useEffect(() => onKey((k, e) => {
    if (e.key === '?') { setKeys(v => !v); return true }
    if (k === 'escape') { setKeys(false); return false }  // Esc also lets go of a stage (the pipeline strip's)
    if (k === 'd') { go('Ramp'); return true }
    if (k === 'n' && !useStore.getState().replay) { go('Navigation'); return true }
    if (k === 'u' && !useStore.getState().replay) { go('Runs'); return true }
    return false
  }), [])
  let page: React.ReactNode
  if (replay) page = screen === 'Ramp' ? <Ramp /> : screen === 'Replay' ? <ReplayDetails /> : <ReplayPage />
  else page = screen === 'Setup' ? <Setup /> : screen === 'System' ? <System /> : screen === 'Ramp' ? <Ramp /> : screen === 'Navigation' ? <NavPage /> : screen === 'Runs' ? <RunsPage /> : <Operate />
  return <>
    <Top onKeys={() => setKeys(v => !v)} />
    <Suspense fallback={<div className="v3main"><div className="wmsg">Loading…</div></div>}>{page}</Suspense>
    {keys && <Keys onClose={() => setKeys(false)} replay={!!replay} />}
  </>
}
