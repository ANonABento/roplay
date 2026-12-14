/* The v2 chrome (plan console_redesign_1213 e1, user 12-13), on every page and never covered:
     [STOP Esc] [PAUSE Space] [one primary action]  state line · since | health | owner | control & dead-man | REAL/TWIN
   then the page tabs and Activity. Calm dark grey (ISA-101): red only for stopped / fault, amber only for paused /
   warn; REAL is violet, a colour no state uses (user: red mixes up with stop). Text panels redraw at most 10 Hz
   (TEXT_HZ); the safety buttons redraw on the store change that moves them. */
import { useEffect, useRef, useState } from 'react'
import * as Popover from '@radix-ui/react-popover'
import { useShallow } from 'zustand/react/shallow'
import { get, go, goTo, useStore, type State } from '../lib/store'
import { send } from '../lib/link'
import { press, stateLine } from '../lib/safety'
import { pauseOn, stopLabel } from '../lib/rules'
import { chromeState, primaryDown, primaryNow, primaryUp, toggleDrawer } from '../lib/chrome'
import { statusItems, worst, type Item } from '../lib/status'
import { breadcrumbs, describe, filterEvents, KINDS, TOAST_MS, TOASTS_MAX, toasts, type Ev, type EventKind, type Fix } from '../lib/events'
import { hasArm, goScenario, pickedPersona, short, usePicks } from '../lib/picks'
import { runningWith } from '../lib/settings'
import type { Speed } from '../lib/speed'
import { useTick } from './util'

export const TEXT_HZ = 10  // the most a text read-out redraws (g5)
const TICK_MS = 1000 / TEXT_HZ
export const RTT_WARN_MS = 150  // as status.ts's Link row
export const HB_LIVE_MS = 500  // a page whose last heartbeat is older is not keeping the robot alive (the dead-man's 0.5 s)

// shown elsewhere: the gate on the state line, the link on the control chip, the robot's own faults on the faults chip (M3)
const CHIP_ELSEWHERE = ['Link', 'Motion gate', 'Robot'], VOICE_ROWS = ['Voice loop', 'Voice board']
const useSafety = () => useStore(useShallow(s => [s.gate, s.lost, s.session, s.gateSince, s.health.robot, s.faults]))  // (faults: Clear fault)

export function StopButton() {
  useSafety()
  const label = stopLabel(chromeState())
  return <button className={'cx-stop hit' + (label === 'STOPPED' ? ' on' : '')} title="STOP (Esc): halt all motion, latched; RESET (hold R) to go on. Never disabled."
    onPointerDown={e => { if (e.button) return; send('stop') }} onContextMenu={e => e.preventDefault()}>
    <span className="cx-sq">■</span>{label}<kbd>Esc</kbd></button>
}

export function PauseButton() {
  useSafety()
  const on = pauseOn(chromeState()), paused = !!get().gate && get().gate![0] === 'pause'
  return <button className={'cx-pause hit' + (on ? ' live' : '') + (paused ? ' on' : '')} aria-disabled={!on}
    title={on ? 'PAUSE (Space): the arms hold their pose; hold Space to resume' : paused ? 'Paused: hold Space (or the primary button) to resume' : 'Nothing is moving: nothing to pause'}
    onPointerDown={e => { if (e.button || !on) return; press('A') }}>❚❚ {paused ? 'PAUSED' : 'PAUSE'}<kbd>Space</kbd></button>
}

/** The one primary action for this state (rules.ts primaryAction). When it is PAUSE, the PAUSE button is it. */
export function PrimaryButton() {
  useSafety()
  const p = primaryNow(), holding = useStore(s => p.slot ? s.holding[p.slot] : false)
  if (p.id === 'pause') return <span className="cx-pri cx-pri-none" title={p.hint}>↑ PAUSE is the action now</span>
  if (p.id === 'none') return <span className="cx-pri cx-pri-none" title={p.hint}>{p.label}</span>
  return <button className={'cx-pri hit' + (p.hold ? ' hold' : '') + (holding ? ' holding' : '') + (p.id === 'clear_fault' ? ' fault' : '')}
    data-primary={p.id} title={(p.hold ? 'Hold 1 s: ' : '') + p.hint + (p.key ? ` (${p.hold ? 'hold ' : ''}${p.key})` : '')}
    onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); primaryDown(p) }}
    onPointerUp={() => primaryUp(p)} onPointerCancel={() => primaryUp(p)} onContextMenu={e => e.preventDefault()}
    onKeyDown={e => { if (e.key === 'Enter') e.preventDefault() }}>
    <span className="cx-fill" /><span className="cx-t">{p.label}</span>{p.key && <kbd>{p.key}</kbd>}</button>
}

/** The gate's state, its reason and how long: health issues are NOT here (they have their own chip). */
export function StateLine() {
  useSafety()
  useTick(1000)
  const { shape, text, title } = stateLine()
  const i = text.indexOf(' · '), head = i < 0 ? text : text.slice(0, i), why = i < 0 ? '' : text.slice(i + 3)
  const g = get().gate, k = get().lost ? 'stop' : g ? g[0] : 'open'
  return <div className={'cx-state k-' + k} title={title || text}><span className="cx-shape">{shape}</span>
    <span className="cx-tx"><b>{head}</b>{why && <small>{why}</small>}</span></div>
}

/** Health apart from the gate: the worst status row and a count; the list on click. NoData is never OK. */
export function HealthChip() {
  useTick(1000)  // health comes at 1 Hz: read it once a second, not on every store change
  const s = get()
  // the gate has the state line and the link the control chip; the voice rows count only while a session runs (no
  // session, no voice loop: normal, so not a colour)
  const it: Item[] = statusItems(s).filter(x => !CHIP_ELSEWHERE.includes(x[0]) && (s.session.live || !VOICE_ROWS.includes(x[0])))
  const bad = it.filter(x => x[1] !== 'ok'), w = bad.length ? worst(bad) : null
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key.toLowerCase() === 'h' && !e.ctrlKey && !e.metaKey && !e.altKey && !(e.target as HTMLElement).closest?.('input,textarea,select')) setOpen(o => !o) }
    addEventListener('keydown', k); return () => removeEventListener('keydown', k)
  }, [])
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger asChild>
      <button className={'cx-chip cx-health hit ' + (w ? 'l-' + w[1] : '')} title={'Health: every status row (H)' + (w ? ` · ${w[0]}: ${w[2]}` : '')} data-chip="health">
        <i className={'cx-dot ' + (w ? w[1] : 'ok')} />{w ? `${bad.length > 1 ? bad.length + ' · ' : ''}${w[0]}: ${w[2]}` : 'Health OK'}</button>
    </Popover.Trigger>
    <Popover.Portal><Popover.Content className="cx-pop" align="start" sideOffset={6}>
      {it.map(([n, l, v]) => <div className="cx-row" key={n}><i className={'cx-dot ' + l} /><span>{n}</span><b>{v}</b></div>)}
      <button className="cx-link" onClick={() => go('System', 'health')}>Open Robot → Health</button>
    </Popover.Content></Popover.Portal>
  </Popover.Root>
}

/** Who moves the robot now (the server's owner: a console job, a session, a script over ssh). */
export function OwnerChip() {
  const o = useStore(s => s.owner)
  const moving = !!o && o.kind !== 'none'
  return <span className={'cx-chip cx-owner' + (moving ? ' on' : '')} data-chip="owner" title="Who moves the robot now (the robot's own view: console jobs, the session, scripts holding the arm)">
    <span className="cx-k">Moving</span>{o ? o.label : '…'}</span>
}

/** The dead-man and the lease: round trip, how many pages keep the robot alive, which page has control. */
export function ControlChip() {
  const rtt = useStore(s => s.rtt), lost = useStore(s => s.lost), lease = useStore(s => s.lease), me = useStore(s => s.page)
  const live = (lease?.pages || []).filter(p => p.hb_ms != null && p.hb_ms < HB_LIVE_MS).length
  const holder = lease?.holder ?? null, mine = !!me && holder === me
  const lvl = lost ? 'bad' : (rtt ?? 0) > RTT_WARN_MS ? 'warn' : 'ok'
  return <Popover.Root>
    <Popover.Trigger asChild>
      <button className={'cx-chip cx-ctl hit l-' + lvl} data-chip="control" title={`Dead-man: this page beats every 100 ms; 0.5 s of silence stops the robot. ${live} page(s) beating. Control: ${mine ? 'this page' : holder || 'no page'} may start or move the robot`}>
        <span className="cx-hb">♥</span>{lost ? 'LINK LOST' : `${rtt ?? '–'} ms`} · {live}p ·{' '}
        <b>{mine ? 'control: you' : holder ? `control: ${holder}` : 'control: free'}</b></button>
    </Popover.Trigger>
    <Popover.Portal><Popover.Content className="cx-pop" align="end" sideOffset={6}>
      <div className="cx-row"><span>This page</span><b>{me || '…'}</b></div>
      {(lease?.pages || []).map(p => <div className="cx-row" key={p.id}><i className={'cx-dot ' + (p.hb_ms != null && p.hb_ms < HB_LIVE_MS ? 'ok' : 'warn')} />
        <span>{p.id}{p.id === me ? ' (this page)' : ''}</span><b>{p.holder ? 'has control · ' : ''}{p.hb_ms == null ? 'no heartbeat yet' : `beat ${p.hb_ms} ms ago`}</b></div>)}
      <p className="cx-note">STOP and PAUSE work from every page. Starting or moving the robot needs control.</p>
      {!mine && <button className="cx-btn" onClick={() => send('lease_take')}>
        {holder ? `Take control from ${holder} (logged)` : 'Take control'}</button>}
      {mine && <button className="cx-link" onClick={() => send('lease_release')}>Let go of control</button>}
    </Popover.Content></Popover.Portal>
  </Popover.Root>
}

/** REAL or TWIN, remembered across reloads, never red: the live session's arm, else what the next session picks. */
export function ArmBadge() {
  const session = useStore(s => s.session), scenarios = useStore(s => s.scenarios), pk = usePicks()
  const sc = goScenario({ scenarios } as State, pk.go)
  const live = session.live || session.state === 'starting' || session.state === 'ready'
  const arm = live ? (session.arm as string | undefined) : hasArm(sc) ? pk.arm : undefined
  if (!arm) return null
  const real = arm === 'real'
  return <span className={'cx-arm' + (real ? ' real' : '')} data-chip="arm"
    title={(live ? 'This session drives ' : 'The next session will drive ') + (real ? 'the REAL robot arm' : 'the twin: nothing moves') + ' (picked on the Session page; remembered on this laptop)'}>
    {real ? '◆ REAL ROBOT' : '◇ TWIN'}{!live && <small>next</small>}</span>
}

/* ---- toasts: a refusal (or losing control) with its reason and its fix, bottom right, linked to Activity */
function fixAction(f: Fix): (() => void) | null {
  if (f.cmd === 'lease_take') return () => send('lease_take')
  if (f.page) return () => goTo(f.page!)
  return null
}
export function FixButton({ fix }: { fix?: Fix }) {
  if (!fix) return null
  const act = fixAction(fix)
  return act ? <button className="cx-fix" onClick={act}>{fix.label}</button>
    : <span className="cx-fix still">{fix.key && <kbd>{fix.key}</kbd>}{fix.label}</span>
}

export function Toasts() {
  const events = useStore(s => s.events), me = useStore(s => s.page), faultsOpen = useStore(s => s.faultsOpen)
  const seen = useRef<number | null>(null)
  const [shown, setShown] = useState<{ ev: Ev; until: number }[]>([])
  const [hover, setHover] = useState(false)
  useEffect(() => {
    if (seen.current === null) { seen.current = events.length; return }  // what the hello brought is history, not news
    const fresh = events.slice(seen.current).filter(e => toasts(e, me))
    seen.current = events.length
    if (fresh.length) setShown(v => v.concat(fresh.map(ev => ({ ev, until: Date.now() + TOAST_MS }))).slice(-TOASTS_MAX))
  }, [events, me])
  useTick(TICK_MS * 5)
  useEffect(() => { if (!hover) setShown(v => v.filter(x => x.until > Date.now())) })
  const vis = faultsOpen ? shown.filter(x => x.ev.kind !== 'fault') : shown  // (the open fault list shows them already)
  if (!vis.length) return null
  return <div className="cx-toasts" onPointerEnter={() => setHover(true)} onPointerLeave={() => { setHover(false); setShown(v => v.map(x => ({ ...x, until: Date.now() + TOAST_MS / 2 }))) }}>
    {vis.map(({ ev }) => <div key={ev.boot + ':' + ev.seq} className={'cx-toast k-' + ev.kind} role="status">
      <div className="cx-tt"><b>{describe(ev, me)}</b><button className="cx-x" aria-label="Dismiss" onClick={() => setShown(v => v.filter(x => x.ev !== ev))}>×</button></div>
      <div className="cx-tm">{ev.source ? ev.source + ' · ' : ''}{ev.by_page ? (ev.by_page === me ? 'this page' : 'page ' + ev.by_page) : ''}</div>
      <div className="cx-ta"><FixButton fix={ev.fix} /><button className="cx-link" onClick={() => toggleDrawer(true)}>Activity <kbd>`</kbd></button></div>
    </div>)}
  </div>
}

/* ---- the Activity drawer (`): one feed of refusals, state, owner, control and commands, kept on the robot per day */
const KIND_WORD: Record<EventKind, string> = { fault: 'Faults', refusal: 'Refusals', state: 'State', owner: 'Owner', lease: 'Control', command: 'Commands' }
export function Activity() {
  const open = useStore(s => s.drawer), events = useStore(s => s.events), me = useStore(s => s.page)
  const [kinds, setKinds] = useState<Set<EventKind>>(() => new Set(KINDS.filter(k => k !== 'command')))
  const [q, setQ] = useState('')
  const [pick, setPick] = useState<Ev | null>(null)
  if (!open) return null
  const rows = filterEvents(events, kinds, q).slice().reverse()
  const flip = (k: EventKind) => setKinds(v => { const n = new Set(v); n.has(k) ? n.delete(k) : n.add(k); return n })
  return <aside className="cx-drawer" aria-label="Activity">
    <div className="cx-dh"><b>Activity</b><span className="cx-note">kept on the robot: $ROPLAY_DATA/events/&lt;day&gt;.jsonl</span>
      <button className="cx-x" aria-label="Close Activity" onClick={() => toggleDrawer(false)}>×</button></div>
    <div className="cx-df">{KINDS.map(k => <button key={k} className={'cx-fk' + (kinds.has(k) ? ' on' : '')} onClick={() => flip(k)}>{KIND_WORD[k]}</button>)}
      <input className="cx-q" placeholder="filter" value={q} onChange={e => setQ(e.target.value)} /></div>
    <div className="cx-dl">{rows.length ? rows.map(ev => <div key={ev.boot + ':' + ev.seq} className={'cx-ev k-' + ev.kind + (pick === ev ? ' on' : '')}
      onClick={() => setPick(pick === ev ? null : ev)}>
      <span className="cx-tm">{new Date(ev.at * 1000).toTimeString().slice(0, 8)}</span><span>{describe(ev, me)}</span>
      {pick === ev && <div className="cx-crumbs" onClick={e => e.stopPropagation()}>
        {ev.fix && <div className="cx-ta"><FixButton fix={ev.fix} /></div>}
        <span className="cx-k">Just before</span>
        {breadcrumbs(events, ev).map(b => <div key={b.seq} className="cx-crumb"><span className="cx-tm">{new Date(b.at * 1000).toTimeString().slice(0, 8)}</span>{describe(b, me)}</div>)}
      </div>}
    </div>) : <div className="cx-note">Nothing yet{kinds.size < KINDS.length ? ' (some kinds are filtered out)' : ''}.</div>}</div>
  </aside>
}

export function ActivityButton() {
  const n = useStore(s => s.events.filter(e => e.kind === 'refusal').length)
  return <button className="cx-tab hit" onClick={() => toggleDrawer()} title="Activity: refusals, state, owner and control changes (`)">Activity{n ? <small>{n}</small> : null}<kbd>`</kbd></button>
}

/* ---- "Running with" (plan e1, Q3: always shown): every setting the current or next session uses, each a link to its
   one control on Robot -> Settings (no mirrored controls, Q21). Redrawn once a second (the speed cap's age). */
/** What the live session's brain was offered (M6b: the persona x scenario skill set, as the voice process logged it). */
const offeredCount = (sess: Record<string, unknown>) => {
  const o = sess.skills_offered as { gestures?: string[]; tools?: string[] } | undefined
  return o ? ` · ${(o.gestures || []).length} gestures, ${(o.tools || []).length} tools` : ''
}
export function RunningWith() {
  useTick(1000)
  const s = get(), pk = usePicks.getState()
  const sp = s.health.speed as Speed | undefined
  const sess = s.session, live = sess.live || sess.state === 'starting' || sess.state === 'ready'
  const sc = live ? (sess.scenario_name || sess.scenario) : goScenario(s, pk.go)?.name
  const per = live ? sess.persona : pickedPersona(s, pk)?.name
  const chips = runningWith({
    settings: { ...(s.setup.settings || {}) }, info: s.setup.info as any, speedText: sp?.cap_rad_s != null ? sp.cap_rad_s.toFixed(2) : null,
    contact: ((s.health.robot || {}) as any).power?.contact, contactInfo: s.setup.contact as any,
    who: sc || per ? `${sc || '?'} / ${short(per || '?')}${offeredCount(sess)}` : null,
  })
  return <div className="cx-run" aria-label="Running with">
    <span className="cx-k">{live ? 'Running with' : 'Next session'}</span>
    {chips.map(c => <button key={c.key} className={'cx-rc hit' + (c.level !== 'ok' ? ' l-' + c.level : '')} data-chip={'run-' + c.key} title={c.title} onClick={() => goTo(c.to)}>
      <span className="cx-k">{c.label}</span>{c.value}</button>)}
  </div>
}
