/* Parts of the chrome kept from the first top bar: the page frame tint, the speed pill and the session tag. The safety
   buttons, the state line and the chips are ui/Chrome.tsx (v2, plan e1). */
import { useEffect, useState } from 'react'
import { useStore } from '../lib/store'
import { speedView, type Speed } from '../lib/speed'
import { useTick } from './util'

/** The whole-page frame: amber while paused, red while stopped or the link is lost. */
export function useBodyState() {
  const gate = useStore(s => s.gate), lost = useStore(s => s.lost)
  useEffect(() => {
    const kind = gate ? gate[0] : null, B = document.body.classList
    B.toggle('linklost', lost); B.toggle('paused', !lost && kind === 'pause'); B.toggle('stopped', !lost && kind === 'stop')
  }, [gate, lost])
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
