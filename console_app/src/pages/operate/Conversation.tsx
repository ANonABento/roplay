/* Conversation: the customer on the left, the robot on the right, from the voice loop's log. Chat
   shows speech only; Full trace adds tool calls, system lines and errors. */
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { model, splitWords, wordsFor, type Item } from '../../lib/conv'
import { now, prefs, useStore } from '../../lib/store'
import { onKey } from '../../lib/safety'
import { Pane, Seg, useTick } from '../../ui/util'
import { accent, usePicks } from '../../lib/picks'
import { sessionLlm } from '../../lib/status'
import { StageBar } from '../../ui/StageBar'
import { SightList } from './Sight'


function Text({ text }: { text: string }) {
  return <>{splitWords(text).map((p, i) => p.hit ? <mark key={i}>{p.t}</mark> : <span key={i}>{p.t}</span>)}</>
}
function Bubble({ it }: { it: Item }) {
  const chips = it.chips.length ? <div className="meta">{it.chips.map((c, i) => c.cls === 'play'
    ? <span key={i} className="play" title="The reply as the speaker got it (silence where audio arrived late). Click: play here; right-click: save"
      onClick={e => { new Audio(c.src).play().catch(() => { (e.target as HTMLElement).textContent = 'not found (rotated out?)' }) }}
      onContextMenu={e => { e.preventDefault(); const a = document.createElement('a'); a.href = c.src!; a.download = c.src!.split('/').pop()!; a.click() }}>{c.t}</span>
    : <span key={i} className={c.cls}>{c.t}</span>)}</div> : null
  if (it.kind === 'cust' || it.kind === 'bot') return <div className={'b ' + it.kind}><Text text={it.text} />{chips}</div>
  if (it.kind === 'partial') return <div className="b partial">{it.text}</div>
  if (it.kind === 'sight') return <div className="sys sight" title="A glance (a brain turn triggered by sight) led to this; every glance is in the Sight view">
    <b>{it.label}</b><span className="tx">{it.text}</span>{it.chips.map((c, i) => <span key={i} className="c">{c.t}</span>)}<span className="t">{it.ts}</span></div>
  if (it.kind === 'timing') return <div className="sys timing"><div className="hd"><b>{it.label}</b><span>{it.text}</span><span className="t">{it.ts}</span></div><StageBar look={it.times} reh={it.reh} compact /></div>
  if (it.kind === 'arm') return <div className={'sys tools arm ' + (it.status || '')} title={it.say || undefined}>
    <b>{it.label}</b><span className="tx"><span>{it.text}</span>{it.say && <em>{it.say}</em>}</span>
    {it.chips.map((c, i) => <span key={i} className={c.cls}>{c.t}</span>)}<span className="t">{it.ts}</span></div>
  return <div className={'sys ' + (it.kind === 'sys' ? '' : it.kind)}><b>{it.label}</b><span>{it.text}</span><span className="t">{it.ts}</span></div>
}

function Timeline() {
  useTick(250)
  const t1 = now(), t0 = t1 - 30, x = (t: number) => (t - t0) / 30 * 100
  return <div className="tl">{model.segs.filter(s => (s.b ?? t1) >= t0).map((s, i) => s.k === 'x'
    ? <i key={i} className="x" style={{ left: x(s.a).toFixed(2) + '%' }} />
    : <i key={i} className={s.k} style={{ left: Math.max(0, x(s.a)).toFixed(2) + '%', width: Math.max(.4, x(s.b ?? t1) - Math.max(0, x(s.a))).toFixed(2) + '%' }} />)}
    <span>30s</span></div>
}

const PHASE = { customer: 'customer speaking', thinking: 'thinking', speaking: 'speaking', idle: 'listening' }

export function Conversation() {
  useStore(s => s.convVersion)
  usePicks(p => p.accentN)  // a new accent colour re-draws
  const session = useStore(s => s.session), personas = useStore(s => s.personas), H = useStore(s => s.health), llmUrl = useStore(s => s.llmUrl)
  // the view: chat (speech, the arm, what sight led to), full trace (+ tool calls, system lines, errors), sight (every glance)
  const [mode, setMode] = useState<'chat' | 'trace' | 'sight'>(() => (['chat', 'trace', 'sight'] as const)[prefs.get('convmode', 0)] || 'chat')
  const trace = mode === 'trace'
  const setTrace = (f: (t: boolean) => boolean) => setMode(m => { const v = f(m === 'trace') ? 'trace' : 'chat'; prefs.set('convmode', v === 'trace' ? 1 : 0); return v })
  const [show, setShow] = useState({ tools: true, system: true, err: true })
  useEffect(() => onKey(k => { if (k === 't') { setTrace(t => !t); return true } return false }), [])

  const log = useRef<HTMLDivElement>(null), stick = useRef(true)
  useLayoutEffect(() => { const el = log.current; if (el && stick.current) el.scrollTop = el.scrollHeight })

  const p = personas.find(x => x.id === model.live.persona)
  const words = wordsFor(p, model.live.scenario)
  const items = model.items.filter(it => it.kind === 'cust' || it.kind === 'bot' || it.kind === 'partial' || it.kind === 'arm' || it.kind === 'timing' || it.kind === 'sight'
    || (trace && (it.kind === 'tools' ? show.tools : it.kind === 'err' ? show.err : show.system)))

  // at most one notice, the most important first: crashed > no session > busy > paused/ending > warming > LLM down > nothing said yet
  const noSess = !session.live && !session.busy, warming = session.live && (session.ready === false || session.state === 'ready'), crashed = noSess && session.ended
  // the voice follows the motion gate (one system state): PAUSE holds the arm and the voice together
  const held = session.live && !session.busy && (session.voice === 'paused' || session.voice === 'ending') ? session.voice : null
  const llm = sessionLlm(useStore.getState()), llmDown = !!(llm && llm.ok === false && (H.procs || {}).voice), hasTurns = model.items.some(i => i.kind === 'cust' || i.kind === 'bot')
  const k = crashed ? (session.ended?.crash === false ? 'ended' : 'crashed') : noSess ? 'none' : session.busy ? 'busy' : held ? held : warming ? 'warming' : llmDown ? 'llm' : hasTurns ? null : 'empty'
  const notice = !k ? null : k === 'llm'
    ? { title: 'LLM not responding', text: 'The customer can keep talking; replies resume when it is back.', m: `${llm.err || 'no answer'} from ${(session.mode === 'tools' ? 'Edge-LLM' : llmUrl).replace(/^https?:\/\//, '')}`, kind: 'warn' as const }
    : {
      title: { crashed: 'Session ended: the voice loop crashed', ended: 'Session ended', none: 'No session running', busy: `Session ${session.busy}…`, paused: 'Paused: not listening, not talking', ending: 'Stopped: the session is ending', warming: 'Starting: not listening yet', empty: 'No conversation yet' }[k],
      text: { crashed: `${session.ended?.why}. Start session (G) to start it again; the Session page (S) to change who or what.`, ended: `${session.ended?.why}. Start session (G) to start another; the Session page (S) to change who or what.`, none: 'Start one on the Session page (S): pick a scenario and a persona, then Start session (G); GO when it is Ready.', busy: '', paused: 'The arm holds, the reply was cut, and nothing said now gets an answer. RESUME (hold Space) carries on; RESET or END SESSION from here.', ending: 'The voice loop is closing: the arm goes home if it can and the session log is written.', warming: session.state === 'ready' ? 'Ready: loaded, voice muted. Hold GO (Space): the gate opens, the robot greets and listens.' : 'Starting: RESET, then the voice loads (about 30 s); each step shows on the Session page (S).', empty: 'The robot answers when a customer speaks.' }[k],
      m: k === 'empty' ? 'mic live · waiting for speech' : undefined, kind: k === 'crashed' || k === 'paused' || k === 'ending' ? 'warn' as const : undefined,
    }
  const mic = session.live ? model.mic : null, f = model.front
  const pct = (v: number) => Math.max(0, Math.min(100, v)) + '%'
  // the arm at work (a tool: the twin's or the real arm) counts as busy, not idle
  const robot = model.arm ? `${model.phase === 'speaking' ? 'speaking · ' : ''}arm: ${model.arm.what} ${Math.max(0, now() - model.arm.at) | 0}s` : model.phase === 'speaking' ? 'speaking' : 'idle'
  return (
    <Pane id="p-conv" title="Conversation" notice={mode === 'sight' && model.sight.length ? null : notice} className={llmDown && !noSess ? 'amberline' : ''}
      tools={<Seg value={mode} title="Chat / Full trace (T) / Sight" onChange={v => { setMode(v); prefs.set('convmode', v === 'trace' ? 1 : v === 'sight' ? 2 : 0) }}
        options={[['chat', 'Chat'], ['trace', 'Full trace'], ['sight', 'Sight', 'Every glance: the frames it saw, its answer, its time, and the skipped ones with why']]} />}>
      <div className="who" style={{ ['--persona' as any]: accent(model.live.persona, personas) }}>
        <div className="av">{p ? p.name.replace(/^The /, '')[0] : '?'}</div>
        <div className="nm"><b>{p ? p.name : '—'}</b> <span style={{ color: 'var(--mute)' }}>{model.live.scenario ? model.live.scenario.replace(/_/g, ' ') : ''}</span>
          <div className="sub">{p ? `${words.length} boost words${model.live.vocabN != null ? ` · ${model.live.vocabN} in the recogniser` : ''}` : 'waiting for the voice loop'}</div></div>
        <span className={'speak ' + (held ? 'idle' : model.phase)}>{held === 'paused' ? 'paused' : held === 'ending' ? 'ending' : PHASE[model.phase]}</span>
      </div>
      {mode === 'sight' ? <SightList /> : <>
      {trace && <div className="filters">show <button className="on" disabled>speech</button>
        {(['tools', 'system', 'err'] as const).map(f => <button key={f} className={show[f] ? 'on' : ''} onClick={() => setShow({ ...show, [f]: !show[f] })}>
          {f === 'err' ? 'errors' : f}{f === 'err' && model.errN > 0 && <i className="n">{model.errN}</i>}</button>)}</div>}
      <div className="log" ref={log} onScroll={e => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}>
        {items.map(it => <Bubble key={it.id} it={it} />)}
      </div></>}
      {words.length > 0 && <div className="heard" title="The persona's boost words; the ones heard so far are marked">
        {words.slice(0, 40).map(w => <span key={w} className={'word' + (model.heard.has(w.toLowerCase()) ? ' hit' : '')}>{w}</span>)}</div>}
      <div className="voice">
        <div className="meters">
          <div>Mic <b className="num">{mic ? mic.db.toFixed(0) + ' dB' : '–'}</b></div><div>Speech <b className="num">{mic ? mic.p.toFixed(2) : '–'}</b></div>
          <div>Board <b className="num">{f?.cpu != null ? f.cpu.toFixed(0) + '%' : '–'}</b></div><div>Robot <b>{robot}</b></div>
          <div className="bar"><i style={{ width: mic ? pct((mic.db + 60) / 60 * 100) : 0 }} /></div>
          <div className="bar"><i style={{ width: mic ? pct(mic.p * 100) : 0 }} /></div>
          <div className="bar"><i style={{ width: f?.cpu != null ? pct(f.cpu) : 0 }} /></div>
          <div className="bar"><i style={{ width: model.phase === 'speaking' || model.arm ? '100%' : 0, background: model.arm ? 'var(--tool)' : 'var(--persona)' }} /></div>
        </div>
        <Timeline />
      </div>
    </Pane>
  )
}
