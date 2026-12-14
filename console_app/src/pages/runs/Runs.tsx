/* Runs (plan console_redesign_1213 f5, M9; user Q30: every kind grouped by day, low priority and minimal; Q31: our own
   three.js replay, no Rerun; Q32: notes on the timeline). For debugging what happened (a fault, a refusal, a bad pick)
   and for turning real runs into twin and data work.
   - left: every saved run of the last N days by day (GET /review/list, stat-only on the robot), filtered by kind;
   - right: one run (GET /review/run): its verdict, the 3-D replay when it has a trajectory (the measured arm, or the
     rehearsal; the plan's path beside it), ONE time cursor over the timeline's marks (events, warning lines, notes),
     what was said and done around the cursor, and the notes (POST /review/note: at the cursor, kept on the robot).
   Read only: nothing here sends a command or touches the gate. Nothing polls: the list loads on open and on Refresh.
   Update budget (g5): the 3-D pose and the cursor follow every animation frame on the laptop; the text below follows
   the cursor at most TEXT_HZ. */
import { useEffect, useMemo, useRef, useState } from 'react'
import { useStore } from '../../lib/store'
import { onKey } from '../../lib/safety'
import { useJson } from '../../lib/http'
import { describe } from '../../lib/events'
import { runUrl, type TrajFile } from '../../lib/planview'
import {
  clockOf, dayLabel, dayOf, fmtT, groupByDay, lastAt, marksOf, replayOf, RUN_KINDS, spanOf, stageAt, stepMark, ticks, tOf, xOf,
  type Mark, type RunKind, type RunList, type RunRow, type RunView,
} from '../../lib/timeline'
import { Replay } from './Replay'
import './runs.css'

const DAYS = [7, 14, 30, 90]
const TEXT_HZ = 10
const SPEEDS = [1, 4]
const AROUND = 6  // lines / events shown before the cursor in "around the cursor"

/** The cursor: seconds into the run, shared by the replay, the timeline and the text (subscribers, not React state, so
 *  playing at the display rate re-renders nothing but what follows it). */
export class Cursor {
  t = 0
  private subs = new Set<(t: number) => void>()
  set(t: number) { this.t = t; this.subs.forEach(f => f(t)) }
  sub(f: (t: number) => void) { this.subs.add(f); f(this.t); return () => { this.subs.delete(f) } }
}
/** React state that follows the cursor at most `hz` times a second. */
function useCursorT(c: Cursor, hz = TEXT_HZ): number {
  const [t, setT] = useState(c.t)
  useEffect(() => {
    let last = 0, timer: ReturnType<typeof setTimeout> | null = null
    const off = c.sub(x => {
      const now = performance.now(), wait = 1000 / hz - (now - last)
      if (wait <= 0) { last = now; setT(x) } else if (!timer) timer = setTimeout(() => { timer = null; last = performance.now(); setT(c.t) }, wait)
    })
    return () => { off(); if (timer) clearTimeout(timer) }
  }, [c, hz])
  return t
}

const idFromHash = () => { const m = /^#runs\/(.+)$/.exec(location.hash); return m ? decodeURIComponent(m[1]) : null }

export function Runs() {
  const [days, setDays] = useState(14)
  const list = useJson<RunList>(`/review/list?days=${days}`)
  const [on, setOn] = useState<Set<RunKind>>(() => new Set(RUN_KINDS.map(k => k[0])))
  const [sel, setSel] = useState<string | null>(idFromHash)
  const pick = (id: string) => { setSel(id); try { history.replaceState(null, '', '#runs/' + encodeURIComponent(id)) } catch { /* file:// */ } }
  const runs = list.data?.runs || []
  const counts = useMemo(() => Object.fromEntries(RUN_KINDS.map(([k]) => [k, runs.filter(r => r.kind === k).length])), [runs])
  const groups = useMemo(() => groupByDay(runs, on), [runs, on])
  const today = dayOf(list.data?.now || Date.now() / 1000)
  return <div className="v3main rn">
    <div className="rn-bar">
      <b className="rn-title">Runs</b>
      {RUN_KINDS.map(([k, label]) => <button key={k} className={'rn-chip' + (on.has(k) ? ' on' : '')} aria-pressed={on.has(k)} data-kind={k}
        onClick={() => { const n = new Set(on); n.has(k) ? n.delete(k) : n.add(k); setOn(n) }}>{label} <small>{counts[k] || 0}</small></button>)}
      <span className="rn-fill" />
      <label className="rn-days">last <select value={days} onChange={e => setDays(+e.target.value)}>{DAYS.map(d => <option key={d} value={d}>{d} days</option>)}</select></label>
      <button className="rn-btn" onClick={list.reload} disabled={list.loading} title="List the saved runs again (nothing on this page polls)">{list.loading ? 'Loading…' : 'Refresh'}</button>
    </div>
    <div className="rn-body">
      <aside className="rn-list" data-runs={runs.length}>
        {list.err && <div className="rn-err">{list.err}</div>}
        {list.data?.cut && <div className="rn-note">only the newest {runs.length} are listed: pick fewer days</div>}
        {!list.loading && !runs.length && !list.err && <div className="rn-empty">No saved runs in the last {days} days. Sessions, picks, plays on the robot, rally stages and faults land here as the robot writes them.</div>}
        {groups.map(([day, rs]) => <section key={day} className="rn-day">
          <h3 className="rn-dayh">{dayLabel(day, today)} <small>{rs.length}</small></h3>
          {rs.map(r => <RowBtn key={r.id} r={r} sel={sel === r.id} onPick={() => pick(r.id)} />)}
        </section>)}
      </aside>
      <main className="rn-main">{sel ? <RunPane key={sel} id={sel} /> : <div className="rn-empty rn-pick">Pick a run on the left: its replay, its events and the notes on it.</div>}</main>
    </div>
  </div>
}

const verdictWord = (ok: boolean | null | undefined) => ok === true ? 'ok' : ok === false ? 'FAIL' : ''
function RowBtn({ r, sel, onPick }: { r: RunRow; sel: boolean; onPick: () => void }) {
  return <button className={'rn-row' + (sel ? ' on' : '')} data-run={r.id} data-ok={r.ok === undefined ? '' : String(r.ok)} onClick={onPick} title={r.why || r.id}>
    <span className="rn-time">{clockOf(r.at).slice(0, 5)}</span>
    <span className="rn-kind">{r.kind}</span>
    <span className="rn-label">{r.label}</span>
    {r.notes ? <span className="rn-nn" title={`${r.notes} note(s)`}>✎{r.notes}</span> : null}
    {r.has3d && <span className="rn-3dtag" title="has a trajectory: a 3-D replay">3D</span>}
    {r.ok !== undefined && <span className={'rn-v ' + (r.ok ? 'ok' : 'bad')}>{verdictWord(r.ok)}</span>}
  </button>
}

function RunPane({ id }: { id: string }) {
  const run = useJson<RunView>('/review/run?id=' + encodeURIComponent(id))
  const v = run.data
  const [file, setFile] = useState<TrajFile | null>(null)
  const [trajErr, setTrajErr] = useState<string | null>(null)
  useEffect(() => {
    setFile(null); setTrajErr(null)
    if (!v?.traj) return
    let live = true
    fetch(runUrl(v.traj)).then(r => r.ok ? r.json() : Promise.reject(new Error(`${r.status}`))).then(f => { if (live) setFile(f) }, e => { if (live) setTrajErr(`the trajectory did not load (${e.message})`) })
    return () => { live = false }
  }, [v?.traj])
  const cursor = useMemo(() => new Cursor(), [id])
  if (run.err && !v) return <div className="rn-err">{run.err}</div>
  if (!v) return <div className="rn-empty">Loading…</div>
  return <Loaded v={v} file={file} trajErr={trajErr} cursor={cursor} reload={run.reload} />
}

function Loaded({ v, file, trajErr, cursor, reload }: { v: RunView; file: TrajFile | null; trajErr: string | null; cursor: Cursor; reload: () => void }) {
  const rp = useMemo(() => replayOf(file), [file])
  const d = spanOf(v, rp.pose)
  const marks = useMemo(() => marksOf(v), [v])
  const t = useCursorT(cursor)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  // play: the cursor at the display rate, to the end
  useEffect(() => {
    if (!playing) return
    let raf = 0, last = performance.now()
    const step = (now: number) => {
      const nt = cursor.t + (now - last) / 1000 * speed; last = now
      if (nt >= d) { cursor.set(d); setPlaying(false); return }
      cursor.set(nt); raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, d, cursor])
  useEffect(() => onKey(k => {
    if (k !== 'arrowleft' && k !== 'arrowright') return false
    const n = stepMark(marks, cursor.t, k === 'arrowright' ? 1 : -1)
    if (n !== null) { setPlaying(false); cursor.set(n) }
    return true
  }), [marks, cursor])
  const has3d = !!v.traj
  return <div className="rn-run" data-kind={v.kind} data-ok={v.ok === null ? '' : String(v.ok)} data-3d={has3d ? 'yes' : 'no'}>
    <div className="rn-head">
      <b className="rn-name">{v.label}</b>
      <span className="rn-kind">{v.kind}</span>
      {v.ok !== null && <span className={'rn-v ' + (v.ok ? 'ok' : 'bad')}>{verdictWord(v.ok)}</span>}
      <span className="rn-why" title={v.why}>{v.why}</span>
      <span className="rn-fill" />
      <span className="rn-win" title="the run's window on the robot's clock">{dayLabel(dayOf(v.t0), dayOf(Date.now() / 1000))} {clockOf(v.t0)} → {clockOf(v.t1)}</span>
    </div>
    {(v.events_cut || v.lines_cut) && <div className="rn-note">{v.events_cut ? 'only the newest events of this window are shown. ' : ''}{v.lines_cut ? 'only the newest part of this session\'s log is shown.' : ''}</div>}
    <div className={'rn-stage' + (has3d ? '' : ' no3d')}>
      {has3d && <div className="rn-3d">
        <Replay rp={rp} scene={v.scene || null} cursor={cursor} />
        <div className="rn-3dtag2" data-replay={rp.pose ? 'on' : trajErr ? 'err' : 'wait'}>{rp.pose ? <>{rp.what}{rp.plan ? ' · the plan\'s path beside it' : ''}{stageAt(rp.pose, rp.offset + t) ? ' · ' + stageAt(rp.pose, rp.offset + t) : ''}</> : trajErr || 'loading the trajectory…'}</div>
      </div>}
      <Around v={v} t={t} />
    </div>
    <Timeline d={d} marks={marks} cursor={cursor} playing={playing} t={t}
      onPlay={() => { if (cursor.t >= d) cursor.set(0); setPlaying(!playing) }} speed={speed} setSpeed={setSpeed} stop={() => setPlaying(false)} />
    <div className="rn-lower">
      <EventList v={v} marks={marks} t={t} jump={x => { setPlaying(false); cursor.set(x) }} />
      <Notes v={v} t={t} reload={reload} />
    </div>
  </div>
}

/** The run's own record (what its file says: a pick's rehearsal and real verdicts, a rally's pass lines), then what it
 *  says at the cursor: a session's lines just before it, the events just before it. */
function Around({ v, t }: { v: RunView; t: number }) {
  const li = lastAt(v.lines, v.t0, t)
  const lines = v.lines.slice(Math.max(0, li - AROUND + 1), li + 1)
  const evs = v.events.filter(e => e.kind !== 'command' && e.at - v.t0 <= t).slice(-AROUND)
  return <section className="rn-around" data-lines={lines.length}>
    <h3 className="rn-h">At {fmtT(t)} <small>{clockOf(v.t0 + t)}</small></h3>
    <Detail v={v} />
    {v.lines.length > 0 && <div className="rn-sub">Said and logged{lines.length ? '' : ': nothing yet'}</div>}
    {lines.map((l, i) => <div key={li - i} className={'rn-ln' + (/^WARN/i.test(l.lvl) ? ' warn' : /^(ERROR|CRIT)/i.test(l.lvl) ? ' bad' : '')}><span>{fmtT(l.at - v.t0)}</span><i>{l.src}</i> {l.msg.split('\n')[0]}</div>)}
    <div className="rn-sub">Events{evs.length ? '' : ': none yet'}</div>
    {evs.map(e => <div key={e.boot + ':' + e.seq} className={'rn-ln' + (e.kind === 'refusal' ? ' warn' : e.kind === 'fault' && e.what === 'raised' ? ' bad' : '')}><span>{fmtT(e.at - v.t0)}</span><i>{e.kind}</i> {describe(e)}</div>)}
  </section>
}

function Detail({ v }: { v: RunView }) {
  // one level of nesting flattened (a pick's rehearsal / real), the rally's pass lines apart; `pass` is the header's verdict
  const rows: [string, unknown][] = []
  for (const [k, x] of Object.entries(v.detail)) {
    if (k === 'lines' || k === 'pass' || x === null || x === undefined) continue
    if (typeof x === 'object' && !Array.isArray(x)) { for (const [k2, y] of Object.entries(x as Record<string, unknown>)) if (y !== null && y !== undefined && typeof y !== 'object') rows.push([`${k} ${k2}`, y]) }
    else if (typeof x !== 'object') rows.push([k, x])
  }
  const lines = v.detail.lines as Record<string, { value: unknown; need: unknown; ok: boolean }> | undefined
  return <div className="rn-detail">
    {rows.map(([k, x]) => <div key={k} className="rn-kv"><span>{k.replace(/_/g, ' ')}</span><b>{String(x)}</b></div>)}
    {lines && Object.entries(lines).sort((a, b) => Number(a[1].ok) - Number(b[1].ok)).map(([k, l]) =>
      <div key={k} className={'rn-kv' + (l.ok ? '' : ' bad')} data-line={k}><span>{k}</span><b>{l.ok ? 'PASS' : 'FAIL'} {String(l.value)} <small>(needs {String(l.need)})</small></b></div>)}
  </div>
}

/** The one time cursor: ticks, the marks (full height: events, notes; short: commands, warning lines), drag or click to
 *  move it. The cursor's line follows every frame (a subscriber), the rest at TEXT_HZ. */
function Timeline({ d, marks, cursor, playing, onPlay, speed, setSpeed, t, stop }: { d: number; marks: Mark[]; cursor: Cursor; playing: boolean; onPlay: () => void; speed: number; setSpeed: (s: number) => void; t: number; stop: () => void }) {
  const box = useRef<HTMLDivElement>(null), line = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(0)
  useEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(el.clientWidth)); ro.observe(el); setW(el.clientWidth)
    return () => ro.disconnect()
  }, [])
  useEffect(() => cursor.sub(x => { if (line.current) line.current.style.transform = `translateX(${xOf(x, d, w)}px)` }), [cursor, d, w])
  const drag = (e: React.PointerEvent) => {
    const el = box.current!
    const at = (ev: { clientX: number }) => cursor.set(tOf(ev.clientX - el.getBoundingClientRect().left, d, el.clientWidth))
    stop(); at(e); el.setPointerCapture(e.pointerId)
    const move = (ev: PointerEvent) => at(ev), up = () => { el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up) }
    el.addEventListener('pointermove', move); el.addEventListener('pointerup', up)
  }
  return <div className="rn-tl">
    <button className="rn-btn rn-play" onClick={onPlay} data-act="runs-play" title="Play the run from the cursor (on this laptop only)">{playing ? '❚❚' : '▶'}</button>
    <select className="rn-speed" value={speed} onChange={e => setSpeed(+e.target.value)} title="playback speed">{SPEEDS.map(s => <option key={s} value={s}>{s}×</option>)}</select>
    <span className="rn-now" data-t={t.toFixed(2)}>{fmtT(t)} / {fmtT(d)}</span>
    <div className="rn-track" ref={box} onPointerDown={drag} data-marks={marks.length}>
      {ticks(d, w).map(x => <span key={x} className="rn-tick" style={{ left: xOf(x, d, w) }}>{fmtT(x).replace(/\.0$/, '')}</span>)}
      {marks.map(m => <i key={m.key} className={`rn-mark ${m.level}${m.major ? ' major' : ''}`} style={{ left: xOf(m.t, d, w) }} title={`${fmtT(m.t)} ${m.label}`} />)}
      <div className="rn-cur" ref={line} />
    </div>
    <span className="rn-hint" title="← / → : the previous / next mark">← →</span>
  </div>
}

/** Every event and warning line of the run, in time order; what is past the cursor is dimmed; a click puts the cursor
 *  there. */
function EventList({ v, marks, t, jump }: { v: RunView; marks: Mark[]; t: number; jump: (t: number) => void }) {
  const [cmds, setCmds] = useState(false)
  const shown = marks.filter(m => m.src !== 'note' && (cmds || m.major || m.src === 'line'))
  const n = v.events.filter(e => e.kind === 'command').length
  return <section className="rn-evs">
    <h3 className="rn-h">Events <small>{shown.length}</small>
      <label className="rn-cmds"><input type="checkbox" checked={cmds} onChange={e => setCmds(e.target.checked)} /> commands ({n})</label></h3>
    <div className="rn-scroll">
      {!shown.length && <div className="rn-empty">No events in this run's window (the event spine keeps them from 12-13 on).</div>}
      {shown.map(m => <button key={m.key} className={`rn-ev ${m.level}` + (m.t > t + 0.05 ? ' later' : '')} onClick={() => jump(m.t)}><span>{fmtT(m.t)}</span> {m.label}</button>)}
    </div>
  </section>
}

function Notes({ v, t, reload }: { v: RunView; t: number; reload: () => void }) {
  const page = useStore(s => s.page)
  const [text, setText] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const add = async () => {
    setBusy(true); setErr(null)
    try {
      const r = await fetch('/review/note', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ run: v.id, t, text, page }) })
      if (!r.ok) throw new Error(await r.text())
      setText(''); reload()
    } catch (e) { setErr(`not saved: ${String((e as Error).message || e)}`) } finally { setBusy(false) }
  }
  return <section className="rn-notes">
    <h3 className="rn-h">Notes <small>{v.notes.length} · kept on the robot</small></h3>
    <div className="rn-scroll">
      {v.notes.map((n, i) => <div key={i} className="rn-noterow"><span>{fmtT(n.t)}</span> {n.text}</div>)}
    </div>
    <div className="rn-add">
      <textarea id="rn-text" value={text} onChange={e => setText(e.target.value)} placeholder={`a note at ${fmtT(t)}: what went wrong, what the twin should learn`} rows={2} maxLength={500} />
      <button className="rn-btn" onClick={add} disabled={busy || !text.trim()} data-act="runs-note">Add at {fmtT(t)}</button>
    </div>
    {err && <div className="rn-err">{err}</div>}
  </section>
}
