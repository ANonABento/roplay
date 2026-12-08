/* Replay: a recorded session in the same world + conversation + plan views as Operate, on one clock, with a time
   scrubber. The server (replay.py) gives the session's voice-log lines, looks and picks (/replay/session) and the world
   as it stood at a time (/replay/world); the conversation is rebuilt from the lines up to the scrubber's time by the
   same code that reads the live log (conv.ts), the world from that time's look and pick (v3's own loaders). Nothing is
   live: every picture says it is a replay (the strip shows the look's own frames, the badges say "replay"). */
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { prefs, set, setReplayClock, useStore } from '../store'
import { onKey } from '../safety'
import { conv, type LogLine } from '../conv'
import { robotView } from '../robot3d'
import { byDay, stampText, type Entry, type Index } from '../replay'
import { get3, onWorld, set3, use3, type LayerId } from '../v3/store3'
import type { World } from '../v3/types'
import { computeLive } from './liveproj'
import { eventsOf, linesUpTo, nearestEvent, type TimeEvent } from './replaylogic'
import { WorkArea } from './Operate'

// a replay has no live depth: the look's own points stand in (coloured by its masks)
const REPLAY_VIEW: { on: LayerId[]; off: LayerId[] } = { on: ['robot', 'lookpts', 'fitted'], off: ['depth', 'lidar'] }

interface Session { name: string; kind: 'voice' | 'pick'; t0: number; t1: number; lines: LogLine[]; looks: { stamp: string; at: number }[]; picks: { name: string; at: number; item?: string | null; ok?: boolean | null }[]; persona?: string | null; real?: boolean }

const getJSON = (u: string) => fetch(u).then(r => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json() })
const clock = (t: number) => new Date(t * 1000).toTimeString().slice(0, 8)

function RunList({ index, sel, onSel }: { index: Index | null; sel: string | null; onSel: (e: Entry) => void }) {
  const [q, setQ] = useState('')
  const shown = useMemo(() => (index?.entries || []).filter(e => (e.kind === 'voice' || e.kind === 'pick') && (!q || (e.title + ' ' + e.name + ' ' + (e.item || '')).toLowerCase().includes(q.toLowerCase()))), [index, q])
  return <aside className="nruns">
    <input placeholder="filter sessions" value={q} onChange={e => setQ(e.target.value)} aria-label="Filter sessions" onKeyDown={e => e.stopPropagation()} />
    <div className="nrlist">
      {!index && <div className="hint">Reading the saved runs…</div>}
      {byDay(shown).map(([day, es]) => <Fragment key={day}>
        <div className="nrday">{day}</div>
        {es.map(e => <button key={e.name} className={'nrrow ' + e.kind + (sel === e.name ? ' on' : '')} onClick={() => onSel(e)} title={e.name}>
          <span className="mono">{e.stamp ? stampText(e.stamp).slice(6) : '—'}</span>
          <span className={'nrk ' + e.kind}>{e.kind === 'voice' ? (e.real ? 'voice·real' : 'voice') : e.real ? 'pick·real' : 'pick'}</span>
          <span className="nrt">{e.title}</span>
        </button>)}
      </Fragment>)}
    </div>
  </aside>
}

const KIND_COL: Record<string, string> = { heard: '#e2e8f0', reply: '#a78bfa', tool: '#38bdf8', look: '#f59e0b', pick: '#22c55e', barge: '#fb923c', error: '#ef4444' }

function Scrubber({ s, t, setT, playing, setPlaying, speed, setSpeed, ev }: {
  s: Session; t: number; setT: (t: number) => void; playing: boolean; setPlaying: (p: boolean) => void; speed: number; setSpeed: (v: number) => void; ev: TimeEvent[]
}) {
  const bar = useRef<HTMLDivElement>(null), span = Math.max(1, s.t1 - s.t0)
  const x = (at: number) => `${Math.max(0, Math.min(100, (at - s.t0) / span * 100))}%`
  const at = (clientX: number) => { const r = bar.current!.getBoundingClientRect(); return s.t0 + Math.max(0, Math.min(1, (clientX - r.left) / r.width)) * span }
  const [hover, setHover] = useState<TimeEvent | null>(null)
  const drag = useRef(false)
  const near = nearestEvent(ev, t, 1.5)
  return <div className="nscrub">
    <button className="lt" onClick={() => setPlaying(!playing)} title="Play / pause (P)">{playing ? '❚❚' : '▶'}</button>
    <div className="wgrp">{[1, 4, 16].map(v => <button key={v} className={'lt' + (speed === v ? ' on' : '')} onClick={() => setSpeed(v)} title={`${v}x`}>{v}x</button>)}</div>
    <span className="ntime num" title="The scrubber's time (the robot's wall clock) and how far into the session">{clock(t)} <small>+{(t - s.t0).toFixed(0)} / {span.toFixed(0)} s</small></span>
    <div className="nbar" ref={bar}
      onPointerDown={e => { drag.current = true; e.currentTarget.setPointerCapture(e.pointerId); setPlaying(false); setT(at(e.clientX)) }}
      onPointerMove={e => { const a = at(e.clientX); setHover(nearestEvent(ev, a, span / 150)); if (drag.current) setT(a) }}
      onPointerUp={() => { drag.current = false }} onPointerLeave={() => setHover(null)}>
      <div className="ntrack" />
      {ev.map((e, i) => <i key={i} className={'nmk ' + e.kind + (e.ok === false ? ' bad' : '')} style={{ left: x(e.at), background: KIND_COL[e.kind] }} />)}
      <div className="nhead" style={{ left: x(t) }} />
      {hover && <div className="ntip" style={{ left: x(hover.at) }}><b>{hover.kind}</b> {clock(hover.at)} · {hover.text.slice(0, 80)}</div>}
    </div>
    <span className="nev" title={near?.text}>{near ? <><i style={{ background: KIND_COL[near.kind] }} />{near.kind}: {near.text.slice(0, 60)}</> : <span className="hint">{ev.length} events</span>}</span>
  </div>
}

export function ReplayPage() {
  const [index, setIndex] = useState<Index | null>(null)
  const [sel, setSel] = useState<Entry | null>(null)
  const [s, setS] = useState<Session | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [t, setTraw] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const look = use3(st => st.look)

  const open = useCallback((e: Entry) => {
    setSel(e); prefs.set('nrp:sel', e.name); setS(null); setErr(null); setPlaying(false)
    getJSON('/replay/session?name=' + encodeURIComponent(e.name)).then((x: Session) => {
      setS(x)
      // start where it gets interesting: the first thing heard, else the start
      const first = x.lines.find(l => l.ev?.k === 'heard')?.at
      setTraw(first != null ? Math.max(x.t0, first - 3) : x.t0)
    }).catch(x => setErr(String(x)))
  }, [])
  useEffect(() => {
    getJSON('/replay/index').then((x: Index) => {
      setIndex(x)
      const n = prefs.get<string | null>('nrp:sel', null)
      const e = x.entries.find(e => e.name === n) || x.entries.find(e => e.kind === 'voice' && (e.turns || 0) > 0) || x.entries.find(e => e.kind === 'pick')
      if (e) open(e)
    }).catch(x => setErr(String(x)))
  }, [open])
  // while here: a "session" so the conversation reads as one (the replay server says none is live)
  useEffect(() => {
    const was = useStore.getState().session
    set3({ pageView: REPLAY_VIEW, stage: null })
    return () => { set({ session: was }); set3({ replayAt: null, pageView: null }); setReplayClock(null) }
  }, [])
  useEffect(() => { if (s) set({ session: { live: true, busy: null, state: 'live', ready: true, voice: 'live', persona: s.persona || undefined } }) }, [s])

  const ev = useMemo(() => s ? eventsOf(s.lines, s.looks, s.picks) : [], [s])
  const setT = useCallback((x: number) => { if (s) setTraw(Math.max(s.t0, Math.min(s.t1, x))) }, [s])

  // the time -> the conversation (now), the world (debounced: one request in flight)
  const lastN = useRef(-1), wReq = useRef(0)
  useEffect(() => {
    if (!s) return
    set3({ replayAt: t }); setReplayClock(t)
    const L = linesUpTo(s.lines, t)
    if (L.length !== lastN.current) { lastN.current = L.length; conv.history(L) }
    const id = ++wReq.current
    const h = setTimeout(() => {
      getJSON(`/replay/world?name=${encodeURIComponent(s.name)}&at=${t}`).then((w: World) => { if (id === wReq.current) onWorld(w) }).catch(() => {})
    }, playing ? 250 : 80)
    return () => clearTimeout(h)
  }, [s, t, playing])
  useEffect(() => { lastN.current = -1 }, [s])
  // the robot, posed as the look saw it (the copy has no joint stream); the live projection follows that pose
  useEffect(() => { robotView.setStill(look?.joints || null); setTimeout(() => computeLive(true), 300) }, [look])

  // play
  useEffect(() => {
    if (!playing || !s) return
    let raf = 0, last = performance.now()
    const step = (now: number) => {
      const dt = (now - last) / 1000; last = now
      setTraw(x => { const n = x + dt * speed; if (n >= s.t1) { setPlaying(false); return s.t1 } return n })
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, s])
  useEffect(() => onKey((k, e) => {
    if (!s) return false
    if (k === 'p') { setPlaying(p => !p); return true }
    if (k === 'arrowleft' || k === 'arrowright') {
      const fwd = k === 'arrowright', cur = get3().replayAt ?? t
      if (e.shiftKey) { const n = fwd ? ev.find(x => x.at > cur + 0.01) : [...ev].reverse().find(x => x.at < cur - 0.01); if (n) setT(n.at) }
      else setT(cur + (fwd ? 5 : -5))
      return true
    }
    return false
  }), [s, ev, t, setT])

  return <div className="nreplay">
    <RunList index={index} sel={sel?.name || null} onSel={open} />
    {s ? <WorkArea id="next-replay" top={<Scrubber s={s} t={t} setT={setT} playing={playing} setPlaying={setPlaying} speed={speed} setSpeed={setSpeed} ev={ev} />} />
      : <div className="v3main nempty"><div className="wmsg">{err ? `Not readable: ${err}` : sel ? 'Reading the session…' : 'Pick a recorded session'}</div></div>}
  </div>
}
