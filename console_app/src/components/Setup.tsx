/* Setup: what must be true before Go live (Preflight), and the session bar: persona, scenario, voice,
   Go live. The persona / role / pose / LLM / audio editors are still on the classic page (linked). */
import { useEffect, useState } from 'react'
import { send } from '../link'
import { cancelHold, onKey, press, setNavAfter } from '../safety'
import { robotToLocal, useStore, type Scenario, type State } from '../store'
import { FIX, preflight, rank, type Item } from '../status'
import { accent } from './Conversation'
import { useTick, useWant } from './util'

/* picks shared with the classic page (same keys) */
const shared = {
  get<T>(k: string, d: T): T { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v) } catch { return d } },
  set(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* private window */ } },
}
const BRAIN_WORD: Record<string, string> = { tools: 'Tool brain (Gemma, Edge-LLM)', llm: 'Chat only (no tools)', echo: 'Echo (no LLM)' }
const roleName = (s: State, id?: string) => (s.roles.find(r => r.id === id) || {}).name || String(id || '').replace(/_/g, ' ')

type Go = { scenario: string; role?: string }
function goScenario(s: State, go: Go): Scenario | null {
  if (go.scenario === 'live') {
    const brain = ({ edge: 'tools', echo: 'echo' } as Record<string, string>)[(s.setup.settings || {}).brain] || 'llm'
    return { id: 'live', name: 'Live, no scenario', role: go.role || 'fast_food_counter', live: true, options: { brain, greet: 'auto', filler_after_s: 0.8 }, adhoc: true }
  }
  return s.scenarios.find(x => x.id === go.scenario && !x.error && x.live) || null
}

function fixFor(s: State, n: string, l: string): null | { label: string; hold?: boolean; cmd?: any; off?: boolean; classic?: string } {
  const S = s.setup.settings || {}, gate = s.gate
  if ((n === 'Motion gate' && gate && gate[0] === 'stop') || (n === 'Arms at start pose' && l !== 'ok' && (s.setup.poses || {})[S.start_pose])) return { label: 'Hold: RESET', hold: true }
  if (n === 'Start pose') return { label: 'Save a pose (classic page)', classic: '/#setup' }
  if (n === 'Brain' && (S.brain === 'local' || S.brain === 'edge'))
    return s.setup.llm_job ? { label: `${s.setup.llm_job.action}ing…`, off: true } : { label: `Start ${S.brain === 'local' ? 'llama.cpp' : 'Edge-LLM'}`, cmd: { cmd: 'llm', action: 'start', brain: S.brain } }
  return null
}

function Check({ s, it }: { s: State; it: Item }) {
  const [n, l, v] = it, f = l !== 'ok' ? fixFor(s, n, l) : null
  const [holding, setHolding] = useState(false)
  return <div className={'ck ' + (l === 'ok' ? '' : l)}>
    <i className={'dot ' + l} /><b>{n}</b><span>{v}</span>
    {l !== 'ok' && FIX[n] && <em>{FIX[n]}</em>}
    {f && (f.hold
      ? <button className={'btn fixb pri hit' + (holding ? ' holding' : '')}
        onPointerDown={e => { if (e.button) return; e.currentTarget.setPointerCapture?.(e.pointerId); setHolding(true); press('B') }}
        onPointerUp={() => { setHolding(false); cancelHold('B') }} onPointerCancel={() => { setHolding(false); cancelHold('B') }}>{f.label}</button>
      : f.classic ? <a className="btn fixb hit" style={{ display: 'inline-flex', alignItems: 'center', textDecoration: 'none', color: 'inherit' }} href={f.classic}>{f.label}</a>
        : <button className="btn fixb hit" disabled={f.off} onClick={() => f.cmd && send(f.cmd)}>{f.label}</button>)}
  </div>
}

export function Setup() {
  const s = useStore()
  useTick(1000)
  useWant(() => ({ hz: 2 }), [])  // arms vs the start pose
  const [sel, setSel] = useState<string | null>(() => shared.get('persona', null))
  const [go, setGo] = useState<Go>(() => shared.get('go', { scenario: 'counter_live' }))
  const [tts, setTts] = useState<string>('1.7b')
  useEffect(() => { if (s.session.tts) setTts(s.session.tts) }, [s.session.tts])

  const it = preflight(s).sort((a, b) => rank[b[1]] - rank[a[1]])
  const nb = it.filter(x => x[1] === 'bad').length, nw = it.filter(x => x[1] === 'warn').length

  const sc = goScenario(s, go)
  // no pick yet (or it was removed): the scenario's own persona, else the first one, as the classic page does
  const persona = s.personas.find(p => p.id === sel) || s.personas.find(p => p.id === sc?.persona) || s.personas[0] || null
  const S = s.setup.settings || {}, mode = sc ? (sc.options || {}).brain || 'llm' : 'llm'
  const bid = mode === 'tools' ? 'edge' : mode === 'echo' ? 'echo' : S.brain
  const b = (s.setup.brains || []).find((x: any) => x.id === bid), bl = (s.health.llms || {})[bid]
  const bok = !b || b.id === 'echo' || (bl && bl.ok)
  const btxt = b ? (mode === 'tools' ? 'Tool brain · ' + (bl && bl.ok ? bl.ms + ' ms' : 'Edge-LLM down') : b.id === 'echo' ? 'Echo (no LLM)'
    : ((s.health.running || {})[b.id] || b.name) + ' · ' + (bl && bl.ok ? bl.ms + ' ms' : b.id === 'local' ? 'starts at Go live' : 'down')) : '–'

  const m = s.session, warming = m.live && m.ready === false, locked = m.live || !!m.busy
  const pname = (persona?.name || '').replace(/^The /, '')
  const hint = m.busy ? `Session ${m.busy}…` : warming ? `Starting ${pname}: loading speech models (about 30 s).`
    : m.live ? `Live: ${m.persona} · ${m.scenario && m.scenario !== 'live' ? (m.scenario_name || m.scenario) + ' · ' : ''}${roleName(s, m.role)}${m.mode === 'tools' ? ' · tool brain' : ''} since ${new Date(robotToLocal(m.since || 0)).toTimeString().slice(0, 5)}. END SESSION (hold E) to change it.`
      : nb ? `${nb} to fix in Preflight first.` : 'Ready when you are.'
  const canGo = !locked && !!persona && !!sc
  const goLive = () => {
    if (!canGo) return
    setNavAfter('Operate')
    send({ cmd: 'golive', persona: persona!.id, scenario: sc!.id, role: sc!.role, tts })
  }
  useEffect(() => onKey(k => { if (k === 'g') { goLive(); return true } return false }))

  const pickScenario = (v: string) => {
    const g: Go = v.startsWith('live:') ? { scenario: 'live', role: v.slice(5) } : { scenario: v }
    setGo(g); shared.set('go', g)
    const x = goScenario(s, g)
    if (x && !x.adhoc && x.persona && s.personas.some(p => p.id === x.persona)) { setSel(x.persona); shared.set('persona', x.persona) }
  }
  const live = s.scenarios.filter(x => x.live && !x.error)
  return (
    <div className="screen"><div className="setmain">
      <section className="pane" style={{ flex: '1 1 0' }}>
        <div className="ph"><h2>Preflight</h2><div className="tools"><span className="hint">{nb || nw ? `${nb} to fix · ${nw} to check` : 'all clear'}</span></div></div>
        <div className="stbody">{it.map(x => <Check key={x[0]} s={s} it={x} />)}</div>
        <div className="foot"><span className="hint">Live from the robot. Nothing here moves it, except a RESET you hold (it drives the arms to the start pose).</span>
          <a className="hint" href="/#setup">Personas, roles, start pose, LLM, audio: classic page</a></div>
      </section>
      <div className="gobar">
        <div className="gb-who">
          <div className="av" style={{ background: persona ? accent(persona.id, s.personas) : 'var(--faint)' }}>{pname[0] || '?'}</div>
          <div className="gb-f"><label className="lbl" htmlFor="gb-p">Persona</label>
            <select id="gb-p" value={persona?.id || ''} disabled={locked} onChange={e => { setSel(e.target.value); shared.set('persona', e.target.value) }}>
              {!persona && <option value="">pick a persona</option>}
              {s.personas.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></div>
        </div>
        <div className="gb-f"><label className="lbl" htmlFor="gb-s">Scenario</label>
          <select id="gb-s" value={go.scenario === 'live' ? 'live:' + go.role : go.scenario} disabled={locked} onChange={e => pickScenario(e.target.value)}
            title={sc ? `${sc.name}: ${roleName(s, sc.role)}, ${BRAIN_WORD[mode] || mode}` : ''}>
            {!sc && <option value="">pick a scenario</option>}
            <optgroup label="Scenarios">{live.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>
            <optgroup label="No scenario">{s.roles.filter(r => !r.error).map(r => <option key={r.id} value={'live:' + r.id}>{roleName(s, r.id)}</option>)}</optgroup>
          </select></div>
        <div className={'gb-chip ' + (bok ? '' : b && b.id === 'local' ? 'warn' : 'bad')} title={mode === 'tools' ? 'The tool brain: Gemma on Edge-LLM decides and calls tools' : 'The chat brain picked on the classic page (LLM)'}>
          <span className="lbl">Brain</span><b>{b && <i className={'dot ' + (bok ? 'ok' : b.id === 'local' ? 'warn' : 'bad')} style={{ marginRight: 6 }} />}{btxt}</b></div>
        <div className="gb-f" style={{ flex: '0 1 150px' }}><label className="lbl" htmlFor="gb-v">Voice</label>
          <select id="gb-v" value={tts} disabled={locked} onChange={e => setTts(e.target.value)} title="Speech model for the persona voices">
            <option value="1.7b">Qwen3-TTS 1.7B</option><option value="0.6b">Qwen3-TTS 0.6B</option></select></div>
        <span className="hint gb-hint">{hint}</span>
        <button className="btn pri hit golive" disabled={!canGo} onClick={goLive} title="Start the voice loop with this persona and scenario (G)">
          {m.live ? <>Live <kbd>●</kbd></> : m.busy === 'starting' ? 'Starting…' : <>Go live <kbd>G</kbd></>}</button>
      </div>
    </div></div>
  )
}
