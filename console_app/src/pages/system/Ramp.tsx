/* Ramp: the robot day's checklist (docs/robot_day_runbook.md + the 0.3 -> 0.4 -> 0.5 rad/s speed ramp of
   docs/research/demo1_cap_sweep.md). Each step shows what the logs the scripts wrote say (deploy check,
   braking + lag per speed step, the drop check's frames, the real grips) and the operator's own result.
   Read-only plus notes: it never sends a command and never touches the motion gate (ramp.ts). */
import { Fragment, useEffect, useState } from 'react'
import { counts, dayText, fetchRamp, saveNote, VERDICT_TEXT, type Note, type RampStatus, type Step, type Verdict } from '../../lib/ramp'
import { prefs } from '../../lib/store'

const n1 = (x: unknown, d = 1) => typeof x === 'number' ? x.toFixed(d) : '—'
const Vd = ({ v, title }: { v: Verdict | null | undefined; title?: string }) => <span className={'vd ' + (v || 'none')} title={title}>{VERDICT_TEXT[(v || 'none') as Verdict]}</span>

function Table({ cols, rows }: { cols: [string, string, ((r: any) => React.ReactNode)?][]; rows: Record<string, any>[] }) {
  if (!rows.length) return null
  return <table className="ramp-tbl"><thead><tr>{cols.map(([k, l]) => <th key={k}>{l}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i}>{cols.map(([k, , f]) => <td key={k}>{f ? f(r) : r[k] == null ? '—' : String(r[k])}</td>)}</tr>)}</tbody></table>
}

function Detail({ s, lagWarn }: { s: Step; lagWarn: number }) {
  if (s.id === 'deploy') return <Table cols={[['what', 'check'], ['value', 'value'], ['verdict', '', r => <Vd v={r.verdict} />]]} rows={s.rows || []} />
  if (s.id.startsWith('speed_')) return <>
    <div className="hint">Braking (stop_test.py: every stop under its limit) <Vd v={s.braking} /> · lag (the real runs' receipts at {n1(s.cap_rad_s, 2)} rad/s; check past {lagWarn} mrad of the 100 mrad tube) <Vd v={s.lag} /></div>
    <Table cols={[['file', 'stop test'], ['t', 'when'], ['n', 'stops'], ['halt_ms_max', 'worst halt ms', r => `${n1(r.halt_ms_max, 0)} / ${n1(r.limit_ms, 0)}`],
      ['travel_mrad_max', 'travel mrad', r => n1(r.travel_mrad_max)], ['lag_rad_max', 'lag mrad', r => r.lag_rad_max == null ? '—' : (r.lag_rad_max * 1e3).toFixed(1)], ['verdict', '', r => <Vd v={r.verdict} />]]} rows={s.stops || []} />
    <Table cols={[['file', 'real run'], ['t', 'when'], ['top_speed_rad_s', 'top rad/s', r => n1(r.top_speed_rad_s, 3)], ['tube_max_mrad', 'tube max mrad', r => n1(r.tube_max_mrad)],
      ['clipped_ticks', 'clipped'], ['stops', 'stops'], ['violations', 'violations', r => (r.violations || []).join('; ') || '—'], ['verdict', '', r => <Vd v={r.verdict} />]]} rows={s.runs || []} />
  </>
  if (s.id === 'drops') return <>
    <Table cols={[['session', 'session'], ['item', 'item'], ['where', 'check says'], ['why', 'why'], ['secs', 's', r => n1(r.secs, 2)],
      ['frames', 'frames', r => r.frames ? `${r.frames}${r.frames_here ? '' : ' (not in this copy)'}` : 'not saved'], ['verdict', '', r => <Vd v={r.verdict} />]]} rows={s.rows || []} />
    {!!(s.frames || []).length && <div className="hint mono">frame pairs in a4/drops: {(s.frames || []).join(', ')}</div>}
  </>
  if (s.id === 'grips') return <Table cols={[['t', 'when'], ['item', 'item'], ['kind', 'kind'], ['grip', 'grip'], ['result', 'result'],
    ['gap_m', 'width mm', r => r.gap_m == null ? '—' : (r.gap_m * 1e3).toFixed(1) + (r.item_width_m != null ? ` (item ${(r.item_width_m * 1e3).toFixed(1)})` : '')], ['verdict', '', r => <Vd v={r.verdict} />]]} rows={s.rows || []} />
  return null
}

function NoteBox({ day, s, writable, onSaved }: { day: string; s: Step; writable: boolean; onSaved: (n: Note) => void }) {
  const [v, setV] = useState<Note['verdict']>(s.note?.verdict ?? null)
  const [text, setText] = useState(s.note?.text ?? '')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { setV(s.note?.verdict ?? null); setText(s.note?.text ?? '') }, [day, s.id, s.note?.t])  // eslint-disable-line react-hooks/exhaustive-deps
  const dirty = v !== (s.note?.verdict ?? null) || text !== (s.note?.text ?? '')
  const save = () => { setBusy(true); setErr(null); saveNote(day, s.id, v, text).then(n => { onSaved(n) }).catch(e => setErr(String(e.message || e))).finally(() => setBusy(false)) }
  return <div className="ramp-note">
    <div className="seg" role="radiogroup" aria-label="Operator's result">
      {([[null, 'from logs'], ['pass', 'pass'], ['fail', 'fail'], ['skip', 'skip']] as [Note['verdict'], string][]).map(([k, l]) =>
        <button key={l} className={v === k ? 'on' : ''} disabled={!writable} onClick={() => setV(k)} aria-pressed={v === k}>{l}</button>)}
    </div>
    <textarea value={text} onChange={e => setText(e.target.value)} disabled={!writable} maxLength={1000} aria-label={`Note for ${s.title}`}
      placeholder={writable ? 'what you saw (numbers, video file, why it failed)…' : 'notes are read-only here'} />
    <button className="ghost hit" disabled={!writable || !dirty || busy} onClick={save}>{busy ? 'Saving…' : 'Save note'}</button>
    <span className={'hint' + (err ? ' bad' : '')}>{err ? `not saved: ${err}` : s.note?.t ? `saved ${new Date(s.note.t * 1000).toLocaleTimeString()}${(s.note.history || []).length ? ` · ${(s.note.history || []).length} earlier` : ''}` : writable ? 'kept on the robot in $ROPLAY_DATA/ramp_notes.json' : ''}</span>
  </div>
}

export function Ramp() {
  const [day, setDay] = useState<string | null>(null)
  const [st, setSt] = useState<RampStatus | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [open, setOpen] = useState<Record<string, boolean>>(() => prefs.get('ramp:open', {}))
  const [tick, setTick] = useState(0)
  useEffect(() => {
    let live = true
    const load = () => fetchRamp(day).then(x => { if (live) { setSt(x); setErr(null) } }).catch(e => live && setErr(String(e.message || e)))
    load(); const iv = setInterval(load, 5000)
    return () => { live = false; clearInterval(iv) }
  }, [day, tick])
  const tog = (id: string) => { const n = { ...open, [id]: !open[id] }; setOpen(n); prefs.set('ramp:open', n) }
  const c = st ? counts(st.steps) : null
  return (
    <section className="pane ramppane">
      <div className="ph"><h2 title="The checklist for raising the arm's speed cap on a robot day: per speed step, did braking and lag pass. Read from the logs the scripts write; it sends nothing to the robot">Speed ramp</h2><div className="tools">
        {c && <span className="hint mono">{c.pass} done · {c.fail} failed · {c.open} open</span>}
        <select value={st?.day || ''} onChange={e => setDay(e.target.value || null)} aria-label="Robot day">
          {(st?.days || []).map(d => <option key={d} value={d}>{dayText(d)}</option>)}
        </select>
      </div></div>
      <div className="ramp">
      {err && <div className="ramp-head"><span className="hint bad">/ramp not readable: {err}</span></div>}
      {!st && !err && <div className="ramp-head"><span className="hint">reading the logs…</span></div>}
      {st && st.steps.map(s => <div key={s.id} className="ramp-step" id={'ramp-' + s.id}>
        <button className="ramp-row" onClick={() => tog(s.id)} aria-expanded={!!open[s.id]}>
          <span>{open[s.id] ? '▾' : '▸'}</span>
          <span className="ttl">{s.title}</span>
          <Vd v={s.verdict} title={s.note?.verdict ? `the operator's result (logs: ${VERDICT_TEXT[s.auto]})` : 'from the logs'} />
          <span title="What the logs say">{s.note?.verdict ? <Vd v={s.auto} title="from the logs" /> : <span className="hint">logs</span>}</span>
          <span className="why" title={s.why || ''}>{s.why || ''}{s.note?.text ? ` · note: ${s.note.text}` : ''}</span>
        </button>
        {open[s.id] && <div className="ramp-body">
          <Detail s={s} lagWarn={st.lag_warn_mrad} />
          <NoteBox day={st.day} s={s} writable={st.writable} onSaved={() => setTick(t => t + 1)} />
          {(s.note?.history || []).length > 0 && <div className="hint mono">{(s.note!.history || []).slice().reverse().map((h, i) => <Fragment key={i}>{new Date(h.t * 1000).toLocaleTimeString()} {h.verdict || 'from logs'}: {h.text || '—'}<br /></Fragment>)}</div>}
        </div>}
      </div>)}
      </div>
    </section>
  )
}
