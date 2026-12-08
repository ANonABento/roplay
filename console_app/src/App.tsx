import { useEffect, useState } from 'react'
import { go, useStore } from './store'
import { navAfter, onKey, setNavAfter } from './safety'
import { TopBar } from './components/TopBar'
import { Operate, PanesMenu, usePanes } from './components/Operate'
import { Setup } from './components/setup/Setup'
import { System } from './components/System'
import { Replay } from './components/Replay'
import { Ramp } from './components/Ramp'

function Keys({ onClose }: { onClose: () => void }) {
  const K = (k: string, t: string) => <><kbd>{k}</kbd><span>{t}</span></>
  return (
    <div className="keys" onClick={e => { if (e.target === e.currentTarget) onClose() }}>
      <div className="card" role="dialog" aria-label="Keyboard shortcuts"><h2>Keyboard shortcuts</h2><div className="g">
        <span className="sec lbl">Safety (any screen)</span>
        {K('Space', 'Tap: PAUSE. Hold 1 s: GO (Ready) / START / RESUME')}{K('R', 'Hold 1 s: RESET to the start pose')}{K('E', 'Hold 1 s: END SESSION (tap: STOP while starting)')}
        <span className="sec lbl">Screens</span>
        {K('S / O / Y / D', 'Setup / Operate / System / Ramp (robot-day checklist)')}{K('H', 'Status list')}{K('?', 'This sheet')}{K('Esc', 'Close')}
        <span className="sec lbl">Operate</span>
        {K('1–5', 'Show / hide Cameras, 3D Sim, Conversation, Navigation, Plan')}{K('0', 'Reset the layout')}{K('T', 'Chat / Full trace')}
        <span className="sec lbl">Setup</span>{K('G', 'Start session (when none is running)')}{K('← →', 'Previous / next persona (Personas tab)')}
        <span className="sec lbl">System</span>{K('F', 'Follow logs')}{K('L', 'Log level: All, Warn+, Errors')}{K('X', 'Export logs')}
      </div></div>
    </div>
  )
}

/** After our own Go live: to Operate once the session is up. After END SESSION: back to Setup. */
function useSessionNav() {
  useEffect(() => {
    let was = useStore.getState().session.live
    return useStore.subscribe(s => {
      const m = s.session
      if (m.live && !was && navAfter === 'Operate') { setNavAfter(null); go('Operate') }
      if (!m.live && !m.busy && was && navAfter === 'Setup') { setNavAfter(null); go('Setup') }
      was = m.live
    })
  }, [])
}

export function App() {
  const screen = useStore(s => s.screen), replay = useStore(s => s.replay)
  const panes = usePanes()
  const [keys, setKeys] = useState(false)
  useSessionNav()
  useEffect(() => onKey((k, e) => {
    if (e.key === '?') { setKeys(v => !v); return true }
    if (k === 'escape') { setKeys(false); return true }
    if (k === 'd') { go('Ramp'); return true }
    return false
  }), [])
  return <>
    <TopBar panesMenu={<PanesMenu panes={panes} />} onKeys={() => setKeys(v => !v)} />
    {replay ? (screen === 'Ramp' ? <Ramp /> : <Replay />) : screen === 'Operate' || screen === 'Navigation' ? <Operate panes={panes} /> : screen === 'Setup' ? <Setup /> : screen === 'Ramp' ? <Ramp /> : <System />}
    {keys && <Keys onClose={() => setKeys(false)} />}
  </>
}
