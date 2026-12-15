/* The console: one app, one store, one robot-data socket, one safety link. The chrome (ui/Chrome.tsx, plan e1): STOP,
   the three safety buttons (Space / R / E: the old flow, rules.ts slotMode), the state line and its chips; then the page tabs and Activity. The pages are a list
   (PAGES): add a row to add a tab. */
import { useEffect, useLayoutEffect, useRef, type RefObject } from 'react'
import { get, go, goSkills, set, useStore, type Screen } from './lib/store'
import { onKey } from './lib/safety'
import './lib/chrome'  // the chrome's keys: Esc = STOP, ` = Activity, G = Start session
import { useSessionNav } from './lib/sessionNav'
import { SessionTag, useBodyState } from './ui/TopBar'
import { Activity, ActivityButton, ArmBadge, ControlChip, HealthChip, FaultLink, OwnerChip, RunningWith, SlotButtons, StateLine, StopButton, Toasts } from './ui/Chrome'
import { FaultDrawer, FaultsChip } from './ui/Faults'
import './ui/chrome.css'
import { useFit } from './ui/useFit'
import { KeySheet } from './ui/KeySheet'
import { LinkBanner } from './ui/LinkBanner'
import { PAGE_KEYS, pageOfKey, paletteLabel, sheetGroups } from './lib/keymap'
import { connectWorld, loadRig } from './world/store3'
import { lazyPart } from './ui/lazyPart'
// Every page loads when first opened, in its own chunk (r3 speed: Live and three.js too, so the first load of any other
// page carries no 3-D code; Live is prefetched once the safety link is up, so opening it later doesn't wait).
const loading = <div className="v3main"><div className="wmsg">Loading…</div></div>
const pageChunk = (load: () => Promise<Record<string, unknown>>, name: string, fallback: React.ReactElement | null = loading) =>
  lazyPart<Record<string, never>>(load, name, fallback)
const Operate = pageChunk(() => import('./pages/operate/Operate'), 'Operate')
const PREFETCH_LIVE_MS = 1500  // after the hello: the page in front has drawn; then Live's chunk (three.js) comes in the background
const Setup = pageChunk(() => import('./pages/setup/Setup'), 'Setup')
const System = pageChunk(() => import('./pages/system/System'), 'System')
const Factory = pageChunk(() => import('./pages/factory/Factory'), 'Factory')
const Places = pageChunk(() => import('./pages/places/Places'), 'Places')
const Runs = pageChunk(() => import('./pages/runs/Runs'), 'Runs')
// the command palette (M7): its own chunk (cmdk), loaded on the first Cmd-K, mounted only while open
const PaletteChunk = pageChunk(() => import('./ui/Palette'), 'Palette', null)
function PaletteHost() { return useStore(s => s.palette) ? <PaletteChunk /> : null }
const PALETTE_LABEL = paletteLabel(/Mac|iPhone|iPad/.test(navigator.platform))
const togglePalette = () => set({ palette: !get().palette })

interface Page { id: Screen; label: string; hint: string; Page: React.ComponentType; extra?: React.ComponentType }
/** The tabs, left to right; their keys are in lib/keymap.ts (PAGE_KEYS, with every other key). */
export const PAGES: Page[] = [
  { id: 'Setup', label: 'Session', hint: 'One path to a session: robot ready, what & who, runs with, start (each with its fix)', Page: Setup },
  { id: 'Operate', label: 'Live', hint: 'What the robot does now: the layout follows the task (talk, pick, gesture, nav), with the cameras', Page: Operate, extra: SessionTag },
  { id: 'Places', label: 'Places', hint: 'Where the robot can go: the map, the places (teach by clicking or by voice), hold to go, the step pad', Page: Places },
  { id: 'Runs', label: 'Runs', hint: 'What happened: every saved session, pick, play, rally and fault by day, replayed on one time cursor with its events and your notes', Page: Runs },
  { id: 'System', label: 'Robot', hint: 'Every setting the robot runs with; health, the speed-ramp checklist and the logs', Page: System },
  { id: 'Factory', label: 'Factory', hint: 'The skill factory\'s jobs, stage by stage, and the library of skills, objects and safety (Skills: K)', Page: Factory },
]
const KEYS = sheetGroups()
const keyOf = (id: Screen) => PAGE_KEYS[id].key.toUpperCase()

/** The chrome's height as --cx-h (the drawers open under it, whatever its rows). */
function useHeaderHeight(ref: RefObject<HTMLElement>) {
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const put = () => document.documentElement.style.setProperty('--cx-h', el.offsetHeight + 'px')
    put()
    const ro = new ResizeObserver(put)
    ro.observe(el)
    return () => ro.disconnect()
  }, [ref])
}

function Top({ onKeys }: { onKeys: () => void }) {
  useBodyState()
  const screen = useStore(s => s.screen)
  const r1 = useRef<HTMLDivElement>(null), r3 = useRef<HTMLDivElement>(null)
  useFit(r1)
  useFit(r3)
  const hd = useRef<HTMLElement>(null)
  useHeaderHeight(hd)
  return <header className="cx" ref={hd}>
    <div className="cx-r1" ref={r1}>
      <StopButton /><SlotButtons /><FaultLink />
      <span className="cx-sep" />
      <StateLine />
      <FaultsChip /><HealthChip /><OwnerChip /><ControlChip /><ArmBadge />
    </div>
    <div className="cx-r2">
      <nav style={{ display: 'contents' }}>{PAGES.map(p => <button key={p.id} className={'cx-tab hit' + (screen === p.id ? ' on' : '')} title={`${p.hint} (${keyOf(p.id)})`} onClick={() => go(p.id)}>{p.label}{p.extra && <p.extra />}</button>)}</nav>
      <span className="cx-fill2" />
      <ActivityButton />
      <button className="cx-tab hit" onClick={() => togglePalette()} title="Command palette: every page, setting and robot action" data-chip="palette"><kbd>{PALETTE_LABEL}</kbd></button>
      <button className="cx-tab hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
    </div>
    <div className="cx-r3 cx-run" aria-label="Running with" ref={r3}><RunningWith /></div>
    <LinkBanner />
  </header>
}

let worldOn = false

export function App() {
  const screen = useStore(s => s.screen), gen = useStore(s => s.pageGen), keys = useStore(s => s.keysOpen)
  const setKeys = (f: (v: boolean) => boolean) => set({ keysOpen: f(get().keysOpen) })
  useSessionNav()
  useEffect(() => { loadRig() }, [])
  // the world socket, once the console has said hello (the hello brings the gate)
  const hello = useStore(s => s.gate !== undefined)
  useEffect(() => { if (hello && !worldOn) { worldOn = true; connectWorld() } }, [hello])
  useEffect(() => { if (!hello) return; const t = setTimeout(() => Operate.prefetch(), PREFETCH_LIVE_MS); return () => clearTimeout(t) }, [hello])
  useEffect(() => onKey((k, e) => {
    if (e.key === '?') { setKeys(v => !v); return true }
    if (k === 'escape') { setKeys(() => false); return false }  // Esc also lets go of a stage (the pipeline strip's)
    const p = pageOfKey(k)  // (S / O / Y reach here only if safety.ts let them through; L / K / J are bound here)
    if (p === 'Skills') { goSkills(); return true }
    if (p) { go(p); return true }
    return false
  }), [])
  const P = (PAGES.find(p => p.id === screen) || PAGES[1]).Page
  return <>
    <Top onKeys={() => setKeys(v => !v)} />
    <P key={gen} />
    {keys && <KeySheet groups={KEYS} onClose={() => setKeys(() => false)} />}
    <Activity /><FaultDrawer /><Toasts /><PaletteHost />
  </>
}
