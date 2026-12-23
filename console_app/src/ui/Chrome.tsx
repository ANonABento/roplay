/* The v2 chrome (plan console_redesign_1213 e1, user 12-13), on every page and never covered:
     [STOP Esc] [A Space] [B R] [C E]  state line · since | faults | health | owner | control & dead-man | REAL/TWIN
   (A / B / C: the old three-button safety bar, rules.ts slotMode, restored 12-15: START / GO / PAUSE / RESUME, RESET,
   END SESSION / STOP), then the page tabs and Activity. Calm dark grey (ISA-101): red only for stopped / fault, amber only for paused /
   warn; REAL is violet, a colour no state uses (user: red mixes up with stop). Text panels redraw at most 10 Hz
   (TEXT_HZ); the safety buttons redraw on the store change that moves them. */
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import * as Popover from '@radix-ui/react-popover'
import { useShallow } from 'zustand/react/shallow'
import { get, go, goTo, useStore, type State } from '../lib/store'
import { send } from '../lib/link'
import { buttonTitle, cancelHold, press, stateLine } from '../lib/safety'
import { slotButton, stopLabel, stopShowsReset, type Slot } from '../lib/rules'
import { chromeState, robotFault, toggleDrawer, toggleFaults } from '../lib/chrome'
import { statusItems, worst, type Item } from '../lib/status'
import { breadcrumbs, describe, filterEvents, KINDS, TOAST_MS, TOASTS_MAX, toasts, type Ev, type EventKind, type Fix } from '../lib/events'
import { actedSince, shownAsSticky, stickyHost } from '../lib/task'
import { hasArm, goScenario, pickedPersona, short, usePicks } from '../lib/picks'
import { runningWith } from '../lib/settings'
import { recordingOn } from '../lib/session'
import type { Speed } from '../lib/speed'
import { useTick } from './util'
import { Forms } from './useFit'
import { controlForms, healthForms, ownerForms, reasonForms } from '../lib/chipforms'
import { HELPER, hbCause, hbFix, hbLevel, hbRule, hbShort, hbText, secs } from '../lib/heartbeat'

/* Which chip keeps its long words longest when the laptop is narrow (1 first; lib/fit.ts). The faults chip is short
   and never shortens; the dead-man / control chip always keeps who has control. */
export const PRIO = { control: 1, owner: 2, reason: 3, health: 4, arm: 5 } as const

export const TEXT_HZ = 10  // the most a text read-out redraws (g5)
const TICK_MS = 1000 / TEXT_HZ
export const RTT_WARN_MS = 150  // as status.ts's Link row
export const HB_LIVE_MS = 500  // a page whose last heartbeat is older is not keeping the robot alive (the dead-man's 0.5 s)

// shown elsewhere: the gate on the state line, the link on the control chip, the robot's own faults on the faults chip (M3)
const CHIP_ELSEWHERE = ['Link', 'Heartbeat', 'Motion gate', 'Robot'], VOICE_ROWS = ['Voice loop', 'Voice board']
const useSafety = () => useStore(useShallow(s => [s.gate, s.lost, s.session, s.gateSince, s.health.robot, s.faults]))  // (faults: Clear fault)

export function StopButton() {
  useSafety()
  const label = stopLabel(chromeState())
  return <button className={'cx-stop hit' + (label === 'STOPPED' ? ' on' : '')} title="STOP (Esc): halt all motion, latched; RESET (hold R) to go on. Never disabled."
    onPointerDown={e => { if (e.button) return; send('stop') }} onContextMenu={e => e.preventDefault()}>
    <span className="cx-sq">■</span>{label}<kbd>Esc</kbd></button>
}

/** One of the three safety buttons (rules.ts slotMode / slotButton): greyed when off, a hold fills over 1 s. It goes
 *  through its key's own slot (safety.ts makeHolds), so it does exactly what Space / R / E does. */
export function SlotButton({ slot }: { slot: Slot }) {
  useSafety()
  const holding = useStore(s => s.holding[slot])
  const b = slotButton(chromeState(), slot)
  // a robot fault at START: START keeps working (the server decides) but is not the bright "do this next" any more; the
  // red ▲ Clear fault is (r3 dogfood: NOT READY · a robot fault beside a bright START). Display only.
  const dim = b.mode === 'start' && robotFault(get())
  return <button className={`cx-slot cx-slot${slot} hit${b.hold ? ' hold' : ''}${holding ? ' holding' : ''}${dim ? ' dim' : ''}`} data-slot={slot} data-mode={b.mode}
    disabled={b.off} title={b.off ? `${b.label} (${b.key}): not now` : dim ? 'The robot reports a fault: ▲ Clear fault first (START would likely be stopped by the robot). ' + buttonTitle(b.mode) : buttonTitle(b.mode)}
    onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); press(slot) }}
    onPointerUp={() => cancelHold(slot)} onPointerCancel={() => cancelHold(slot)} onContextMenu={e => e.preventDefault()}
    onKeyDown={e => { if (e.key === 'Enter') e.preventDefault() }}>
    <span className="cx-fill" /><span className="cx-t">{b.label}</span><kbd>{b.key}</kbd></button>
}

/** STOP and RESET in one place (user 12-15): RESET (hold R) when latched STOPPED or waiting at START, else the red STOP. */
export function StopResetButton() {
  useSafety()
  return stopShowsReset(chromeState()) ? <SlotButton slot="B" /> : <StopButton />
}

/** The safety bar (user 12-15): START / GO / PAUSE / RESUME (Space), STOP / RESET (Esc / R), END SESSION (E). */
export function SlotButtons() {
  return <><SlotButton slot="A" /><StopResetButton /><SlotButton slot="C" /></>
}

/** While the robot reports a fault: a small link to the fault list and its guided clear (nothing moves). Was the
 *  "Clear fault" primary button before 12-15; the faults chip opens the same list. */
export function FaultLink() {
  useSafety()
  if (!robotFault(get())) return null
  return <button className="cx-faultlink hit" data-chip="clear-fault" title="The robot reports a fault: open the fault list and its guided Clear fault (nothing moves)"
    onClick={() => toggleFaults(true)}>▲ Clear fault</button>
}

/** The gate's state, its reason and how long: health issues are NOT here (they have their own chip). */
export function StateLine() {
  useSafety()
  useTick(1000)
  const line = stateLine()
  const g = get().gate, k0 = get().lost ? 'stop' : g ? g[0] : 'open'
  // a robot fault at START is not READY (dogfood 12-14: "READY" beside "Clear fault"): the gate is fine, the robot is not
  const fault = k0 === 'start' && robotFault(get())
  // the gate open and no arm job, but the base is on its way to a place (the server's owner: nav): MOVING, not IDLE
  const owner = useStore(s => s.owner), moving = k0 === 'open' && line.text === 'IDLE' && owner?.kind === 'nav'  // (a live session idles: not moving)
  const { shape, text, title } = fault ? { shape: '▲', text: 'NOT READY · a robot fault: Clear fault first', title: 'The gate is at START, but the robot reports a fault: Clear fault (the ▲ Clear fault link or the faults chip), then RESET / START' }
    : moving ? { ...line, text: 'MOVING · ' + owner!.label, title: 'The gate is open and ' + owner!.label + ' moves the robot (the owner chip): PAUSE (Space) holds it' } : line
  const i = text.indexOf(' · '), head = i < 0 ? text : text.slice(0, i), why = i < 0 ? '' : text.slice(i + 3)
  const k = fault ? 'stop' : k0
  return <div className={'cx-state k-' + k} title={title || text} data-fit data-prio={PRIO.reason}><span className="cx-shape">{shape}</span>
    <span className="cx-tx" data-fitbox><b>{head}</b>{why && <small><Forms forms={reasonForms(why)} /></small>}</span></div>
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
        <i className={'cx-dot ' + (w ? w[1] : 'ok')} /><span className="cx-ft" data-fit data-prio={PRIO.health}><Forms forms={healthForms(bad.length, w ? w[0] : null, w ? String(w[2]) : '')} /></span></button>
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
  const f = ownerForms(o?.label)
  return <span className={'cx-chip cx-owner' + (moving ? ' on' : '')} data-chip="owner" data-fit data-prio={PRIO.owner}
    title={`Who moves the robot now: ${o ? o.label : 'not known yet'} (the robot's own view: console jobs, the session, scripts holding the arm; changes are in Activity)`}>
    <Forms forms={[<><span className="cx-k">Moving</span>{f[0]}</>, ...f]} /></span>
}

/** The dead-man and the lease: the heartbeat's worst gap of the last minute as the robot counted it (r3), round trip,
 *  how many pages keep the robot alive, which page has control. The popover says where a gap came from and its fix. */
export function ControlChip() {
  const rtt = useStore(s => s.rtt), lost = useStore(s => s.lost), lease = useStore(s => s.lease), me = useStore(s => s.page)
  const live = (lease?.pages || []).filter(p => p.hb_ms != null && p.hb_ms < HB_LIVE_MS).length
  const holder = lease?.holder ?? null, mine = !!me && holder === me
  const hb = lease?.hb, hl = hbLevel(hb)
  const lvl = lost ? 'bad' : hl === 'bad' ? 'bad' : hl === 'warn' || (rtt ?? 0) > RTT_WARN_MS ? 'warn' : 'ok'
  const cause = hb && hl !== 'ok' ? hbCause(hb, me) : '', fix = hb ? hbFix(hb, hl) : ''
  return <Popover.Root>
    <Popover.Trigger asChild>
      <button className={'cx-chip cx-ctl hit l-' + lvl} data-chip="control" data-hb={hl}
        title={`${hbRule(hb)} ${hbText(hb)}${cause ? ': ' + cause : ''}. ${live} page(s) beating. Control: ${mine ? 'this page' : holder || 'no page'} may start or move the robot`}>
        <span className="cx-hb">♥</span><span className="cx-ft" data-fit data-prio={PRIO.control}><Forms forms={controlForms(lost, rtt, live, mine ? 'control: you' : holder ? `control: ${holder}` : 'control: free', hbShort(hb))} /></span></button>
    </Popover.Trigger>
    <Popover.Portal><Popover.Content className="cx-pop cx-hbpop" align="end" sideOffset={6}>
      <p className="cx-note">{hbRule(hb)}</p>
      <div className="cx-row" data-hbrow="gate"><i className={'cx-dot ' + hl} /><span>Counted by the robot</span>
        <b>{hb ? `last ${secs(hb.gate.last_ms)} · worst ${hb.rule.window_s} s ${secs(hb.gate.worst_ms)}` : 'no report yet'}</b></div>
      {cause && <div className="cx-row"><i className={'cx-dot ' + hl} /><span>Why</span><b>{cause}</b></div>}
      {fix && <div className="cx-row"><i className={'cx-dot ' + hl} /><span>Fix</span><b>{fix}</b></div>}
      {(lease?.pages || []).map(p => { const g = hb?.sources[p.id]
        return <div className="cx-row" key={p.id}><i className={'cx-dot ' + (p.hb_ms != null && p.hb_ms < HB_LIVE_MS ? 'ok' : 'warn')} />
          <span>{p.id}{p.id === me ? ' (this page)' : ''}</span><b>{p.holder ? 'has control · ' : ''}{p.hb_ms == null ? 'no heartbeat yet' : `beat ${p.hb_ms} ms ago`}{g ? ` · worst ${secs(g.worst_ms)}` : ''}</b></div> })}
      <div className="cx-row" data-hbrow="helper"><i className={'cx-dot ' + (!hb?.helper ? 'ok' : hb.helper.counted ? 'ok' : 'warn')} /><span>Heartbeat helper</span>
        <b>{!hb?.helper ? 'not running (scripts/console.sh beater on the Mac)' : `${hb.helper.counted ? 'counted' : 'not counted: no page beat in ' + secs(hb.rule.page_quiet_ms ?? 3000)} · worst ${secs(hb.sources[HELPER]?.worst_ms)}`}</b></div>
      <div className="cx-row"><i className={'cx-dot ' + (hb && (hb.loop.worst_ms ?? 0) > hb.rule.warn_ms ? 'warn' : 'ok')} /><span>Console loop lag</span><b>worst {secs(hb?.loop.worst_ms)}</b></div>
      <div className="cx-row"><i className={'cx-dot ' + ((rtt ?? 0) > RTT_WARN_MS ? 'warn' : 'ok')} /><span>Round trip</span><b>{rtt == null ? '—' : rtt + ' ms'}</b></div>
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
  const rec = recordingOn(session)  // (roplay.recording: people's voices and faces are being recorded on the robot)
  return <span className={'cx-arm' + (real ? ' real' : '')} data-chip="arm"
    title={(live ? 'This session drives ' : 'The next session will drive ') + (real ? 'the REAL robot arm' : 'the twin: nothing moves') + ' (picked on the Session page; remembered on this laptop)' + (rec ? `. ● REC: ${rec}` : '')}>
    {real ? '◆ REAL ROBOT' : '◇ TWIN'}{rec && <b className="cx-rec" data-chip="rec"> ● REC</b>}{!live && <small data-fit data-prio={PRIO.arm}><Forms forms={['next', '']} /></small>}</span>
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

/* Where toasts go (polish 12-14 #5): never over a control. On a page with the 3-D world (Live), inside the world's
   top-left, under its top line (the Layers menu, the read-outs); elsewhere bottom-left (this console puts a row's
   actions on its right). They stack downward / upward from there. */
export const TOAST_DOCK_TOP_PX = 48  // under the world's top line (Layers menu, read-out chips)
export const TOAST_EDGE_PX = 12
export const TOAST_W_PX = 380
const MMAP_ROOM_PX = 200  // the minimap's column at the world's right (world.css .wfoot right:196px)
const TOAST_MIN_W_PX = 240
function dockStyle(): React.CSSProperties {
  const d = document.querySelector<HTMLElement>('[data-toast-dock]')
  const r = d && d.offsetParent ? d.getBoundingClientRect() : null
  if (r && r.width > 2 * TOAST_EDGE_PX && r.height > TOAST_DOCK_TOP_PX) {
    return { left: r.left + TOAST_EDGE_PX, top: r.top + TOAST_DOCK_TOP_PX, right: 'auto', bottom: 'auto', flexDirection: 'column',
      width: Math.min(TOAST_W_PX, Math.max(TOAST_MIN_W_PX, r.width - MMAP_ROOM_PX)), maxHeight: r.height - TOAST_DOCK_TOP_PX - TOAST_EDGE_PX }
  }
  return { left: TOAST_EDGE_PX, bottom: TOAST_EDGE_PX, right: 'auto', top: 'auto', flexDirection: 'column-reverse', width: TOAST_W_PX }
}

/** Toasts: a refusal, a new fault, losing control. A refusal toast closes on this page's next action (a command) or
 *  after TOAST_MS; one the page already shows in a sticky card (Live's task card) is not toasted at all. All stay in
 *  Activity. The pointer on a toast keeps it. */
export function Toasts() {
  const events = useStore(s => s.events), me = useStore(s => s.page), faultsOpen = useStore(s => s.faultsOpen)
  useStore(s => s.screen)  // (a page change moves the dock)
  const seen = useRef<number | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const [shown, setShown] = useState<{ ev: Ev; until: number }[]>([])
  const [hover, setHover] = useState(false)
  useEffect(() => {
    if (seen.current === null) { seen.current = events.length; return }  // what the hello brought is history, not news
    const fresh = events.slice(seen.current).filter(e => toasts(e, me) && !shownAsSticky(e, events, me, stickyHost.n > 0))
    seen.current = events.length
    setShown(v => {
      const kept = v.filter(x => !(x.ev.kind === 'refusal' && actedSince(events, me, x.ev)))  // the operator moved on
      return fresh.length ? kept.concat(fresh.map(ev => ({ ev, until: Date.now() + TOAST_MS }))).slice(-TOASTS_MAX) : kept.length === v.length ? v : kept
    })
  }, [events, me])
  useTick(TICK_MS * 5)
  useEffect(() => { if (!hover) setShown(v => v.filter(x => x.until > Date.now())) })
  useLayoutEffect(() => { if (box.current) Object.assign(box.current.style, Object.fromEntries(Object.entries(dockStyle()).map(([k, v]) => [k, typeof v === 'number' ? v + 'px' : v]))) })
  const vis = faultsOpen ? shown.filter(x => x.ev.kind !== 'fault') : shown  // (the open fault list shows them already)
  if (!vis.length) return null
  return <div className="cx-toasts" ref={box} onPointerEnter={() => setHover(true)} onPointerLeave={() => { setHover(false); setShown(v => v.map(x => ({ ...x, until: Date.now() + TOAST_MS / 2 }))) }}>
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
/** The strip's own row, under the tabs: it may shorten a chip's words (lib/fit.ts), never cut one. */
export function RunningWith() {
  useTick(1000)
  const s = get(), pk = usePicks.getState()
  const sp = s.health.speed as Speed | undefined
  const sess = s.session, live = sess.live || sess.state === 'starting' || sess.state === 'ready'
  const sc = live ? (sess.scenario_name || sess.scenario) : goScenario(s, pk.go)?.name
  const per = live ? (s.personas.find(p => p.id === sess.persona)?.name || sess.persona) : pickedPersona(s, pk)?.name  // (a name, not the id)
  const chips = runningWith({
    settings: { ...(s.setup.settings || {}) }, info: s.setup.info as any, speedText: sp?.cap_rad_s != null ? sp.cap_rad_s.toFixed(2) : null,
    contact: ((s.health.robot || {}) as any).power?.contact, contactInfo: s.setup.contact as any,
    who: sc || per ? { scenario: sc ? String(sc) : null, persona: per ? short(String(per)) : null, offered: offeredCount(sess) } : null,
  })
  return <>
    <span className="cx-k cx-runk">{live ? 'Running with' : 'Next session'}</span>
    {chips.map(c => <button key={c.key} className={'cx-rc hit' + (c.level !== 'ok' ? ' l-' + c.level : '') + (c.unknown ? ' unknown' : '')} data-chip={'run-' + c.key}
      data-fit data-prio={c.prio} title={c.title} onClick={() => goTo(c.to)}><Forms forms={c.forms} /></button>)}
  </>
}
