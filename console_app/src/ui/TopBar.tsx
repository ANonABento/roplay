/* The top bar's parts: the three safety buttons, one status pill (the gate's state on top, its reason or the worst
   health issue under it; the full status list in its drop-down), the speed pill, the session tag. App.tsx lays
   them out with the page tabs. */
import { useEffect, useState } from 'react'
import * as Popover from '@radix-ui/react-popover'
import { useShallow } from 'zustand/react/shallow'
import { go, useStore } from '../lib/store'
import { buttonTitle, cancelHold, HOLD, KEY, LABEL, OFF_LABEL, press, slotMode, stateLine, type Slot } from '../lib/safety'
import { pillText, statusItems, worst } from '../lib/status'
import { speedView, type Speed } from '../lib/speed'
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
  const gate = useStore(s => s.gate), lost = useStore(s => s.lost)
  useEffect(() => {
    const kind = gate ? gate[0] : null, B = document.body.classList
    B.toggle('linklost', lost); B.toggle('paused', !lost && kind === 'pause'); B.toggle('stopped', !lost && kind === 'stop')
  }, [gate, lost])
}

/** One pill for "what state is the robot in, and is anything wrong": the gate's state with its reason, a dot and a
 *  count when the health list has issues. Click (or H): every status row, and the way to System. */
export function StatusPill() {
  const s = useStore()
  useTick(1000)  // the held-for clock
  const { shape, text, title } = stateLine()
  const it = statusItems(s), w = worst(it), bad = it.filter(x => x[1] !== 'ok').length
  const i = text.indexOf(' · '), head = i < 0 ? text : text.slice(0, i), why = i < 0 ? '' : text.slice(i + 3)
  const sub = why || (bad ? pillText(s, it) : '')
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key.toLowerCase() === 'h' && !e.ctrlKey && !e.metaKey && !e.altKey && !(e.target as HTMLElement).closest?.('input,textarea,select')) setOpen(o => !o) }
    addEventListener('keydown', k); return () => removeEventListener('keydown', k)
  }, [])
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild>
        <button className={'pill state hit' + (sub ? ' two' : '')} title={(title || text) + (bad ? ' · ' + pillText(s, it) : '') + ' · Status (H)'}>
          <span className="shape">{shape}</span>
          <span className="tx"><span>{head}</span>{sub && <small>{sub}</small>}</span>
          {bad > 0 && <span className={'iss ' + w[1]} aria-label={bad + ' status rows need a look'}><i className={'dot ' + w[1]} />{bad}</span>}
          <span className="car">▾</span>
        </button>
      </Popover.Trigger>
      <Popover.Portal><Popover.Content className="pop" align="start" sideOffset={8}>
        <div className="row head"><span>{text}</span></div>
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
  return null  // no session: the tab says nothing (Setup starts one)
}
