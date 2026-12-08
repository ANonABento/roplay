import { useEffect, useState } from 'react'
import * as Popover from '@radix-ui/react-popover'
import { useShallow } from 'zustand/react/shallow'
import { go, useStore, type Screen } from '../store'
import { buttonTitle, cancelHold, HOLD, KEY, LABEL, OFF_LABEL, press, slotMode, SLOTS, stateLine, type Slot } from '../safety'
import { pillText, statusItems, worst } from '../status'
import { speedView, type Speed } from '../speed'
import { useTick } from './util'

export function SafetyButton({ slot }: { slot: Slot }) {
  useStore(useShallow(s => [s.gate, s.lost, s.session, s.gateSince]))  // re-render on what slotMode reads
  const holding = useStore(s => s.holding[slot])
  const m = slotMode(slot)
  return (
    <button
      className={`big hit slot${slot}${HOLD[m] ? ' hold' : ''}${holding ? ' holding' : ''}`}
      disabled={m === 'off'} title={buttonTitle(m)} data-mode={m}
      onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); press(slot) }}
      onPointerUp={() => cancelHold(slot)} onPointerCancel={() => cancelHold(slot)}
      onContextMenu={e => e.preventDefault()}
      onKeyDown={e => { if (e.key === 'Enter') e.preventDefault() }}  // Enter on a focused button must not act
    >
      <span className="fill" /><span className="t">{m === 'off' ? OFF_LABEL[slot] : LABEL[m]}</span> <kbd>{KEY[slot]}</kbd>
    </button>
  )
}

/** The whole-page frame: amber while paused, red while stopped or the link is lost. */
export function useBodyState() {
  const gate = useStore(s => s.gate), lost = useStore(s => s.lost), replay = useStore(s => s.replay)
  useEffect(() => {
    const kind = replay ? null : gate ? gate[0] : null, B = document.body.classList
    B.toggle('linklost', lost); B.toggle('paused', !lost && kind === 'pause'); B.toggle('stopped', !lost && kind === 'stop')
  }, [gate, lost, replay])
}

export function StatePill() {
  useStore(useShallow(s => [s.gate, s.lost, s.session, s.active]))
  useTick(1000)  // the held-for clock
  const { shape, text, title } = stateLine()
  // two lines: the state on top, its reason under it (a reason on one line got cut off at 1440 px)
  const i = text.indexOf(' · '), head = i < 0 ? text : text.slice(0, i), why = i < 0 ? '' : text.slice(i + 3)
  return <span className={'pill state' + (why ? ' two' : '')} title={title || text}><span className="shape">{shape}</span>
    <span className="tx"><span>{head}</span>{why && <small>{why}</small>}</span></span>
}

export function HealthPill() {
  const s = useStore()
  useTick(1000)
  const it = statusItems(s), w = worst(it)
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key.toLowerCase() === 'h' && !(e.target as HTMLElement).closest?.('input,textarea,select')) setOpen(o => !o) }
    addEventListener('keydown', k); return () => removeEventListener('keydown', k)
  }, [])
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild>
        <button className={`pill health hit ${w[1] === 'ok' ? '' : w[1]}`} title={pillText(s, it) + ' · Status (H)'}><span className={`dot ${w[1]}`} /><span className="tx">{pillText(s, it)}</span> ▾</button>
      </Popover.Trigger>
      <Popover.Portal><Popover.Content className="pop" align="end" sideOffset={8}>
        {it.map(([n, l, v]) => <div className="row" key={n}><i className={`dot ${l}`} /><span>{n}</span><b>{v}</b></div>)}
        <button className="go" onClick={() => { setOpen(false); go('System') }}>Open System</button>
      </Popover.Content></Popover.Portal>
    </Popover.Root>
  )
}

/** The active joint-speed cap (the robot profile's, or the near / clear mode's when it runs), the person
 * watch and how long since its status last changed. Read-only: hover for where the numbers come from. */
export function SpeedPill() {
  const sp = useStore(s => s.health.speed) as Speed | undefined
  const [at, setAt] = useState(() => Date.now() / 1000)
  useEffect(() => setAt(Date.now() / 1000), [sp])
  useTick(500)
  const age = sp?.updated_age_s != null ? sp.updated_age_s + Math.max(0, Date.now() / 1000 - at) : null
  const v = speedView(sp, age)
  return <span className={'pill speed ' + (v.level === 'ok' ? '' : v.level)} title={v.title} aria-label={'Joint-speed cap: ' + v.text}>
    <span className={'dot ' + v.level} /><span>{v.text}</span><small>{v.sub}</small></span>
}

export function SessionTag() {
  const session = useStore(s => s.session), personas = useStore(s => s.personas)
  const p = personas.find(x => x.id === session.persona)
  const name = p ? p.name.replace(/^The /, '') : (session.persona || '')
  const warming = session.live && session.ready === false
  if (session.state === 'starting') return <span className="sess" title="Start session: its steps are on the Setup bar"><i className="dot warn" />{name} · starting…</span>
  if (session.state === 'ready') return <span className="sess" title="Loaded, voice muted: hold GO (Space)"><i className="dot warn" />{name} · ready: GO</span>
  if (session.busy) return <span className="sess"><i className="dot warn" />{session.busy}…</span>
  if (warming) return <span className="sess"><i className="dot warn" />{name} · starting…</span>
  if (session.live && session.voice === 'paused') return <span className="sess" title="The voice follows PAUSE: not listening or talking until RESUME"><i className="dot warn" />{name} · paused</span>
  if (session.live && session.voice === 'ending') return <span className="sess"><i className="dot warn" />{name} · ending…</span>
  if (session.live) return <span className="sess" title={`Session live: ${session.persona} · ${session.scenario_name || session.scenario || ''}${session.arm ? ' · arm ' + session.arm : ''}`}><i className="dot ok" />{name}</span>
  return <span className="sess" style={{ color: 'var(--faint)' }}>no session</span>
}

/** Replay (no robot): no safety buttons -- there is nothing to stop -- and a plain word saying so. */
function ReplayBar({ dir, onKeys }: { dir: string; onKeys: () => void }) {
  const lost = useStore(s => s.lost), screen = useStore(s => s.screen)
  return (
    <header className="top">
      <span className="rp-badge">REPLAY</span>
      <span className="hint">no robot · read-only · <span className="mono">{dir}</span></span>
      <span className="spacer" />
      <nav className="nav">
        <button className={screen !== 'Ramp' ? 'on' : ''} onClick={() => go('Operate')} title="Saved runs">Runs</button>
        <button className={screen === 'Ramp' ? 'on' : ''} onClick={() => go('Ramp')} title="The robot day's ramp checklist, from the logs (D)">Ramp</button>
      </nav>
      {lost && <span className="pill health bad" title="The replay server isn't answering"><span className="dot bad" /><span className="tx">server gone</span></span>}
      <button className="ghost hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
    </header>
  )
}

export function TopBar({ panesMenu, onKeys }: { panesMenu: React.ReactNode; onKeys: () => void }) {
  useBodyState()
  const screen = useStore(s => s.screen), replay = useStore(s => s.replay)
  if (replay) return <ReplayBar dir={replay} onKeys={onKeys} />
  const tab = (n: Screen, key: string, extra?: React.ReactNode) => (
    <button className={screen === n ? 'on' : ''} title={key} onClick={() => go(n)}>{n}{extra}</button>
  )
  return (
    <header className="top">
      {SLOTS.map(s => <SafetyButton key={s} slot={s} />)}
      <span className="sep" />
      <StatePill />
      <span className="spacer" />
      <SpeedPill />
      <HealthPill />
      <span style={{ visibility: screen === 'Operate' ? 'visible' : 'hidden', display: 'flex' }}>{panesMenu}</span>
      <nav className="nav">{tab('Setup', 'S')}{tab('Operate', 'O', <SessionTag />)}{tab('System', 'Y')}{tab('Ramp', 'D: the robot-day checklist, from the logs')}</nav>
      <button className="ghost hit" onClick={onKeys} title="Keyboard shortcuts (?)">?</button>
    </header>
  )
}
