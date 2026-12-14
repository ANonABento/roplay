/* Parts of the chrome kept from the first top bar: the page frame tint and the session tag. The safety buttons, the
   state line, the chips and the Running-with strip (with the speed cap) are ui/Chrome.tsx (v2, plan e1). */
import { useEffect } from 'react'
import { useStore } from '../lib/store'

/** The whole-page frame: amber while paused, red while stopped or the link is lost. */
export function useBodyState() {
  const gate = useStore(s => s.gate), lost = useStore(s => s.lost)
  useEffect(() => {
    const kind = gate ? gate[0] : null, B = document.body.classList
    B.toggle('linklost', lost); B.toggle('paused', !lost && kind === 'pause'); B.toggle('stopped', !lost && kind === 'stop')
  }, [gate, lost])
}

export function SessionTag() {
  const session = useStore(s => s.session), personas = useStore(s => s.personas)
  const p = personas.find(x => x.id === session.persona)
  const name = p ? p.name.replace(/^The /, '') : (session.persona || '')
  const warming = session.live && session.ready === false
  if (session.state === 'starting') return <span className="sess" title="Start session: its steps are on the Session page (S)"><i className="dot warn" />{name} · starting…</span>
  if (session.state === 'ready') return <span className="sess" title="Loaded, voice muted: hold GO (Space)"><i className="dot warn" />{name} · ready: GO</span>
  if (session.busy) return <span className="sess"><i className="dot warn" />{session.busy}…</span>
  if (warming) return <span className="sess"><i className="dot warn" />{name} · starting…</span>
  if (session.live && session.voice === 'paused') return <span className="sess" title="The voice follows PAUSE: not listening or talking until RESUME"><i className="dot warn" />{name} · paused</span>
  if (session.live && session.voice === 'ending') return <span className="sess"><i className="dot warn" />{name} · ending…</span>
  if (session.live) return <span className="sess" title={`Session live: ${session.persona} · ${session.scenario_name || session.scenario || ''}${session.arm ? ' · arm ' + session.arm : ''}`}><i className="dot ok" />{name}</span>
  return null  // no session: the tab says nothing (Setup starts one)
}
