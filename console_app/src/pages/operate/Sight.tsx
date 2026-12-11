/* Sight (debug): every glance the robot took, from the voice log's sight lines. A glance is a brain turn triggered by
   sight: the frame strip it was shown (served from this console's own data folder), what it answered, how long it
   took, what the near gate saw (the share of the view within R, the share that changed); and every glance skipped,
   with the reason ("nothing changed nearby", "busy: ...", "cooldown"; the head not the glance's, marked: "head in use:
   <who>, <s>", "head moving", "head settling"). */
import { useLayoutEffect, useRef, useState } from 'react'
import { model } from '../../lib/conv'
import { didText, frameUrl, gateText, headSkip, skipText, startedBy, timeText, type SightRec } from '../../lib/sight'

function Frames({ r }: { r: SightRec }) {
  const fs = r.frames || []
  if (!fs.length) return <div className="sg-frames none">no pictures kept</div>
  return <div className="sg-frames">{fs.map((f, i) => <img key={f} src={frameUrl(f)} alt={`frame ${i + 1} of ${fs.length}`} loading="lazy"
    title={r.frames_t ? `t ${r.frames_t[i]?.toFixed(2)} s` : undefined} />)}</div>
}

function Row({ r }: { r: SightRec }) {
  const gate = gateText(r)
  if (r.sight === 'skip') return <div className={'sg-row skip' + (headSkip(r) ? ' head' : '')}>
    <span className="t">{r.ts}</span><span className="what">{skipText(r)}</span>
    <span className="sg-g">{gate}</span></div>
  if (r.sight === 'note') return <div className="sg-row note"><span className="t">{r.ts}</span><span className="what">note: {r.note}</span></div>
  const acted = r.answer === 'acted'
  return <div className={'sg-row glance' + (acted ? ' acted' : '')}>
    <div className="sg-hd"><span className="t">{r.ts}</span><b>{acted ? 'glance → acted' : 'glance → nothing'}</b>
      {r.why && <span className="sg-chip">{startedBy(r.why)}</span>}
      {timeText(r) && <span className="sg-chip num" title="est. = the robot's estimated time, used as the twin's time; here = what it took on this computer">{timeText(r)}</span>}
      <span className="sg-g">{gate}</span></div>
    <Frames r={r} />
    {acted ? <div className="sg-ans"><span className="seen">saw: {r.seen || '—'}</span><span className="did">{didText(r)}</span></div>
      : r.raw ? <div className="sg-ans"><span className="seen">answer: {JSON.stringify(r.raw)}</span></div> : null}
    {r.dropped && r.dropped.length > 0 && <div className="sg-ans warn">not allowed from sight, dropped: {r.dropped.join(', ')}</div>}
  </div>
}

export function SightList() {
  const [skips, setSkips] = useState(true)
  const log = useRef<HTMLDivElement>(null), stick = useRef(true)
  useLayoutEffect(() => { const el = log.current; if (el && stick.current) el.scrollTop = el.scrollHeight })
  const all = model.sight
  const glances = all.filter(r => r.sight === 'glance'), acted = glances.filter(r => r.answer === 'acted').length
  const skipped = all.filter(r => r.sight === 'skip').reduce((a, r) => a + (r.n || 1), 0)
  const rows = all.filter(r => skips || r.sight !== 'skip')
  return <>
    <div className="filters">
      <span className="num">{glances.length} glance{glances.length === 1 ? '' : 's'} · {acted} acted · {skipped} skipped</span>
      <span style={{ marginLeft: 'auto' }} />
      <button className={skips ? 'on' : ''} onClick={() => setSkips(!skips)} title="Show the glances that were skipped, with the reason">skipped</button>
    </div>
    <div className="log sg-log" ref={log} onScroll={e => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}>
      {rows.length ? rows.map((r, i) => <Row key={i} r={r} />)
        : <div className="hint" style={{ padding: 12 }}>No glances yet. With sight on (ROPLAY_SIGHT=1), the robot glances when something changes near it (within R, from the head camera's depth), at most once every 2 s; never while someone speaks or it talks, nor in the cooldown after it reacted.</div>}
    </div>
  </>
}
