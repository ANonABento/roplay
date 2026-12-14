/* Library -> Safety: the speed limits and the guards (left), what one applies to and the speed rule the Skills page's
   slider follows (middle), where it comes from and when it holds (right). Read-only: nothing here changes a limit. */
import { useEffect, useState } from 'react'
import { useJson } from '../../../lib/http'
import { BENCH, type Catalog, type Entry, type SpeedScale } from '../bench/api'
import { chipOf, fmt, limitsAt } from '../bench/logic'
import { PLOT, SAFETY, guardSkills, limitSkills, ruleCurve, scaler, ticks, type Guard, type Limit, type Safety as Data } from './logic'

type Pick = { kind: 'limit' | 'guard'; id: string }
const KIND_WORDS: Record<string, string> = { gesture: 'gestures', planned: 'planned actions', learned: 'learned actions', other: 'brain tools' }
const LABEL_GAP = 3  // px between a marked speed's line and its label (the ceiling's label sits left of its line)
const valueText = (l: Limit) => l.value == null ? '—' : `${+l.value.toFixed(3)} ${l.unit}`

/* ---- the speed rule: one chart per quantity, the same joint-speed axis ---------------------------------------- */
function RuleChart({ scale, which, title, unit, mark }: { scale: SpeedScale; which: 'acc' | 'link'; title: string; unit: string; mark: number | null }) {
  const [hover, setHover] = useState<number | null>(null)
  const pts = ruleCurve(scale, which), yMax = Math.max(0, ...pts.map(p => p[1])) * 1.15
  const s = scaler(scale, yMax), P = PLOT
  const at = hover != null ? limitsAt(scale, hover)[which] : null
  const lines: [number, string, string][] = [[scale.robot, 'safe today', 'bz-rule-cap'], [scale.max, 'ceiling', 'bz-rule-ceil'],
    ...scale.points.filter(p => p.v !== scale.robot).map(p => [p.v, p.from, 'bz-rule-pt'] as [number, string, string])]
  return <figure className="bz-rule">
    <figcaption><b>{title}</b> <span className="hint">{unit}, by joint speed (rad/s)</span>
      <span className="num bz-rule-read">{hover != null ? `${fmt(hover, 2)} rad/s → ${at == null ? 'not limited' : `${fmt(at, 3)} ${unit}`}` : ''}</span></figcaption>
    <svg viewBox={`0 0 ${P.w} ${P.h}`} role="img" aria-label={`${title} by joint speed`}
      onPointerMove={e => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(), v = s.v((e.clientX - r.left) / r.width * P.w); setHover(v >= scale.min && v <= scale.max ? v : null) }}
      onPointerLeave={() => setHover(null)}>
      {ticks(yMax).map(t => <g key={t}><line className="bz-rule-grid" x1={P.pad.l} x2={P.w - P.pad.r} y1={s.y(t)} y2={s.y(t)} />
        <text className="bz-rule-tick" x={P.pad.l - 4} y={s.y(t) + 3} textAnchor="end">{t}</text></g>)}
      {ticks(scale.max).map(t => <text key={t} className="bz-rule-tick" x={s.x(t)} y={P.h - P.pad.b + 13} textAnchor="middle">{t}</text>)}
      {lines.map(([v, label, cls]) => <g key={label} className={cls}><line x1={s.x(v)} x2={s.x(v)} y1={P.pad.t} y2={P.h - P.pad.b} />
        <text x={v >= scale.max ? s.x(v) - LABEL_GAP : s.x(v) + LABEL_GAP} y={P.pad.t + 8} textAnchor={v >= scale.max ? 'end' : 'start'}>{label}</text></g>)}
      {mark != null && <line className="bz-rule-mark" x1={s.x(mark)} x2={s.x(mark)} y1={P.pad.t} y2={P.h - P.pad.b} />}
      <polyline className="bz-rule-line" points={pts.map(([v, y]) => `${s.x(v)},${s.y(y)}`).join(' ')} />
      {hover != null && <g className="bz-rule-hover"><line x1={s.x(hover)} x2={s.x(hover)} y1={P.pad.t} y2={P.h - P.pad.b} />
        {at != null && <circle cx={s.x(hover)} cy={s.y(at)} r={4} />}</g>}
    </svg>
  </figure>
}

function Applies({ skills }: { skills: Entry[] }) {
  const groups = ['gesture', 'planned', 'learned', 'other'].map(k => [k, skills.filter(e => chipOf(e) === k)] as [string, Entry[]]).filter(([, es]) => es.length)
  if (!skills.length) return <p className="hint">No skill names it.</p>
  return <div className="bz-applies">{groups.map(([k, es]) => <div key={k}><small>{KIND_WORDS[k]} · {es.length}</small>
    <p className="bz-tags">{es.map(e => <span key={e.id} title={e.summary}>{e.name}</span>)}</p></div>)}</div>
}

export function Safety() {
  const { data, err } = useJson<Data>(SAFETY)
  const cat = useJson<Catalog>(BENCH.skills)
  const [pick, setPick] = useState<Pick | null>(null)
  useEffect(() => { if (!pick && data?.limits.length) setPick({ kind: 'limit', id: data.limits[0].id }) }, [pick, data])
  const es = cat.data?.entries || [], scale = cat.data?.speed
  const limit = pick?.kind === 'limit' ? data?.limits.find(l => l.id === pick.id) : undefined
  const guard: Guard | undefined = pick?.kind === 'guard' ? data?.guards.find(g => g.id === pick.id) : undefined
  const skills = limit ? limitSkills(limit, es) : guard ? guardSkills(guard, es) : []
  const mark = limit?.unit === 'rad/s' && limit.value != null ? limit.value : null
  const row = (kind: Pick['kind'], id: string, title: string, right: string) =>
    <button key={id} className={'bz-job bz-safety-row' + (pick?.kind === kind && pick.id === id ? ' on' : '')} onClick={() => setPick({ kind, id })}>
      <span className="bz-job-top"><b>{title}</b><span className="num hint">{right}</span></span></button>
  return <div className="bz-body bz-bench">
    <aside className="bz-side bz-bench-list" aria-label="Limits and guards">
      {err && <p className="bz-reason bad">{err}</p>}
      <h3 className="bz-safety-h">Speed limits</h3>
      {data?.limits.map(l => row('limit', l.id, l.title, valueText(l)))}
      <h3 className="bz-safety-h">Guards</h3>
      {data?.guards.map(g => row('guard', g.id, g.id.replace(/_/g, ' '), `${guardSkills(g, es).length} skills`))}
    </aside>
    <div className="bz-bench-mid bz-safety-mid">
      <section><h3>Applies to</h3>{limit && <p className="hint">{limit.when}.</p>}<Applies skills={skills} /></section>
      {scale && <section><h3>The speed rule</h3>
        <p className="hint">What the Skills page's speed slider asks of a gesture at each joint speed: linear between the profile's own points, held flat beyond them. {mark != null ? 'The blue line is this limit.' : ''}</p>
        <div className="bz-rules">
          <RuleChart scale={scale} which="acc" title="Acceleration limit" unit="rad/s²" mark={mark} />
          <RuleChart scale={scale} which="link" title="Hand-speed limit" unit="m/s" mark={mark} />
        </div></section>}
      {cat.err && <p className="bz-reason bad">{cat.err}</p>}
    </div>
    <aside className="bz-detail bz-bench-panel" aria-label="Details">
      {limit ? <>
        <header className="bz-bench-title"><div><small>speed limit</small><h3>{limit.title}</h3></div></header>
        <p className="bz-bench-line">{valueText(limit)}</p>
        <section className="bz-block bz-bench-box"><h4>WHEN</h4><p className="bz-reason">{limit.when[0].toUpperCase() + limit.when.slice(1)}.</p></section>
        {limit.note && <section className="bz-block bz-bench-box"><h4>WHAT IT MEANS</h4><p className="bz-reason">{limit.note}</p></section>}
        <section className="bz-block bz-bench-box"><h4>FROM</h4><p className="mono hint">{limit.source}</p>
          {limit.source.startsWith('profile') && data && <p className="mono hint">{data.profile}</p>}</section>
      </> : guard ? <>
        <header className="bz-bench-title"><div><small>guard · {guard.modes.join(', ')}</small><h3>{guard.id.replace(/_/g, ' ')}</h3></div></header>
        <p className="bz-reason">{guard.summary}</p>
        <section className="bz-block bz-bench-box"><h4>CODE</h4><ul className="bz-obj-notes mono">{guard.code.map(c => <li key={c}>{c}</li>)}</ul></section>
        {guard.source && <section className="bz-block bz-bench-box"><h4>FROM</h4><p className="mono hint">{guard.source}</p></section>}
      </> : <p className="hint">{err || 'Loading…'}</p>}
    </aside>
  </div>
}
