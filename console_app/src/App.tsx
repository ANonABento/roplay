/* The console: one app, one store, one robot-data socket, one safety link. The chrome (ui/Chrome.tsx, plan e1): STOP,
   PAUSE and the one primary action, the state line and its chips; then the page tabs and Activity. The pages are a list
   (PAGES): add a row to add a tab. */
import { useEffect, useState } from 'react'
import { go, useStore, type Screen } from './lib/store'
import { onKey } from './lib/safety'
import './lib/chrome'  // the chrome's keys: Esc = STOP, ` = Activity, G = Start session
import { useSessionNav } from './lib/sessionNav'
import { SessionTag, useBodyState } from './ui/TopBar'
import { Activity, ActivityButton, ArmBadge, ControlChip, HealthChip, OwnerChip, PauseButton, PrimaryButton, RunningWith, StateLine, StopButton, Toasts } from './ui/Chrome'
import { FaultDrawer, FaultsChip } from './ui/Faults'
import './ui/chrome.css'
import { KeySheet, type KeyGroup } from './ui/KeySheet'
import { connectWorld, loadRig } from './world/store3'
import { Operate } from './pages/operate/Operate'
// pages away from Operate load when first opened (their own chunks: the first paint is Operate's). Not React.lazy: on a
// page opened straight from its link (#setup, a reload there), lazy's Suspense retry never committed while the gate and
// health messages kept updating the store (headless Chrome, M5 check; the page stayed "Loading…" until another tab was
// opened). A plain state update when the chunk arrives always renders.
const loading = <div className="v3main"><div className="wmsg">Loading…</div></div>
function pageChunk(load: () => Promise<Record<string, unknown>>, name: string): React.ComponentType {
  let Loaded: React.ComponentType | null = null
  return function Page() {
    const [, loaded] = useState(0)
    useEffect(() => { if (!Loaded) load().then(m => { Loaded = m[name] as React.ComponentType; loaded(n => n + 1) }) }, [])
    return Loaded ? <Loaded /> : loading
  }
}
const Setup = pageChunk(() => import('./pages/setup/Setup'), 'Setup')
const System = pageChunk(() => import('./pages/system/System'), 'System')
const Factory = pageChunk(() => import('./pages/factory/Factory'), 'Factory')

interface Page { id: Screen; label: string; key: string; hint: string; Page: React.ComponentType; extra?: React.ComponentType; keys?: KeyGroup }
/** The tabs, left to right. (S / O / Y are also bound in safety.ts; a new page's key is bound here.) */
export const PAGES: Page[] = [
  { id: 'Setup', label: 'Session', key: 's', hint: 'One path to a session: robot ready, what & who, runs with, start (each with its fix)', Page: Setup,
    keys: ['Session', [['G', 'Start session, or retry from the failed step (when none is running)'], ['← →', 'Previous / next persona (Persona sheet)']]] },
  { id: 'Operate', label: 'Operate', key: 'o', hint: 'The live world, the conversation, the cameras, the map and the drive pad', Page: Operate, extra: SessionTag,
    keys: ['Operate', [['1–7', 'Show a pipeline stage in the world: capture, segment, 3D, fit, twin, rehearse, replay'], ['I', 'Open / close the read-outs (gauges, hand, safety so far)'],
      ['M', 'Open / close the map (range, stations, the drive step)'], ['T', 'Conversation: chat / full trace'], ['C', 'Show / hide the cameras'], ['0', 'Reset the layout']]] },
  { id: 'System', label: 'Robot', key: 'y', hint: 'Every setting the robot runs with; health, the speed-ramp checklist and the logs', Page: System,
    keys: ['Robot', [['F', 'Follow logs'], ['L', 'Log level: All, Warn+, Errors'], ['X', 'Export logs']]] },
  { id: 'Factory', label: 'Factory', key: 'j', hint: 'The skill factory\'s jobs, stage by stage, and the library of items, skills and actions (read-only)', Page: Factory },
]

const KEYS: KeyGroup[] = [
  ['Safety (any page)', [['Esc', 'STOP (latched) whenever something moves or may move; else it only closes'], ['Space', 'Tap: PAUSE. Hold 1 s: GO (Ready) / START / RESUME'],
    ['R', 'Hold 1 s: RESET to the start pose'], ['E', 'Hold 1 s: END SESSION (tap: STOP while starting)'], ['G', 'Start session (when it is the primary action)']]],
  ['Pages', [[PAGES.map(p => p.key.toUpperCase()).join(' / '), PAGES.map(p => p.label).join(' / ')], ['H', 'Health list'], ['`', 'Activity: refusals, state, owner, control'], ['?', 'This sheet']]],
  ...PAGES.flatMap(p => p.keys ? [p.keys] : []),
]

function Top({ onKeys }: { onKeys: () => void }) {
  useBodyState()
  const screen = useStore(s => s.screen)
  return <header className="cx">
    <div className="cx-r1">
      <StopButton /><PauseButton /><PrimaryButton />
      <span className="cx-sep" />
      <StateLine />
      <FaultsChip /><HealthChip /><OwnerChip /><ControlChip /><ArmBadge />
    </div>
    <div className="cx-r2">
      <nav style={{ display: 'contents' }}>{PAGES.map(p => <button key={p.id} className={'cx-tab hit' + (screen === p.id ? ' on' : '')} title={`${p.hint} (${p.key.toUpperCase()})`} onClick={() => go(p.id)}>{p.label}{p.extra && <p.extra />}</button>)}</nav>
      <span className="cx-fill2" />
      <RunningWith />
      <ActivityButton />
      <button className="cx-tab hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
    </div>
  </header>
}

let worldOn = false

export function App() {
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
    const p = PAGES.find(x => x.key === k)
    if (p) { go(p.id); return true }
    return false
  }), [])
  const P = (PAGES.find(p => p.id === screen) || PAGES[1]).Page
  return <>
    <Top onKeys={() => setKeys(v => !v)} />
    <P />
    {keys && <KeySheet groups={KEYS} onClose={() => setKeys(false)} />}
    <Activity /><FaultDrawer /><Toasts />
  </>
}
