/* Display blocks (roplay/viz/blocks.py): one renderer per block kind, picked from RENDERERS by the block's `kind`.
   The factory page and the library draw everything through here, so a stage or a library source that starts giving a
   new shape of data needs no page change, and a kind this file has not met is shown as its JSON rather than dropped. */
import { useState } from 'react'
import { PALETTE } from '../../world/palette'
import { Dot } from '../../world/viz'
import { useJson } from '../../lib/http'
import { refUrl, type Block, type Cell, type Episode, type Links, type Plan } from './api'
import { corners, phaseKeys, planBounds, sideView, unionBounds, type Bounds } from './format'

type Props = { block: Block; links?: Links }
const DASH = '—'

function cellText(v: Cell | undefined): string {
  if (v == null || v === '') return DASH
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toPrecision(4))
  return String(v)
}
/** A cell: yes / no as a mark, a number right-aligned, the rest as text. */
function CellView({ v }: { v: Cell | undefined }) {
  if (typeof v === 'boolean') return <span className={'bz-bool ' + (v ? 'ok' : 'bad')}>{v ? 'yes' : 'no'}</span>
  return <>{cellText(v)}</>
}

function Kv({ block }: Props) {
  return <dl className="bz-kv">{(block.rows || []).map(([k, v], i) => <div key={i}><dt>{String(k)}</dt><dd><CellView v={v} /></dd></div>)}</dl>
}

function Bars({ block }: Props) {
  const rows = (block.rows || []) as [string, number][], max = Math.max(0, ...rows.map(r => Math.abs(r[1])))
  return <div className="bz-bars">{rows.map(([k, v], i) => <div key={i} className="bz-bar" title={`${k}: ${v}`}>
    <span className="bz-bar-k">{k}</span>
    <span className="bz-bar-track"><i style={{ width: `${max ? Math.abs(v) / max * 100 : 0}%` }} /></span>
    <span className="bz-bar-v num">{cellText(v)}</span>
  </div>)}</div>
}

function Table({ block }: Props) {
  const cols = block.columns || [], rows = block.rows || []
  if (!rows.length) return <div className="hint">no rows</div>
  return <div className="bz-tablewrap">
    <table className="bz-table">
      <thead><tr>{cols.map(c => <th key={c}>{c.replace(/_/g, ' ')}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={typeof v === 'number' ? 'num' : ''} title={typeof v === 'string' ? v : undefined}><CellView v={v} /></td>)}</tr>)}</tbody>
    </table>
    {block.total != null && block.total > rows.length && <div className="hint">the first {rows.length} of {block.total} rows</div>}
  </div>
}

const Text = ({ block }: Props) => <pre className="bz-text">{block.text}</pre>
const Json = ({ block }: Props) => <pre className="bz-text">{JSON.stringify(block.data ?? block, null, 1)}</pre>

function Image({ block, links }: Props) {
  const url = refUrl(links, block.ref)
  return url ? <a href={url} target="_blank" rel="noreferrer"><img className="bz-media" src={url} alt={block.title || ''} loading="lazy" /></a> : <div className="hint">no file</div>
}
function Video({ block, links }: Props) {
  const url = refUrl(links, block.ref)
  return url ? <video className="bz-media" src={url} controls preload="metadata" /> : <div className="hint">no file</div>
}

/** A block the server builds when asked (a preview): fetched when first shown, then drawn as whatever it is. */
function Lazy({ block, links }: Props) {
  const { data, err, loading } = useJson<Block>(refUrl(links, block.ref))
  if (data) return <>{data.note && <div className="hint bz-note">{data.note}</div>}<BlockBody block={data} links={links} /></>
  return <div className="hint">{err ? `not built: ${err}` : loading ? 'building…' : ''}</div>
}

// --- drawings ---------------------------------------------------------------------------------------------------
const SHAPE_PX = 72          // the square a shape is drawn in
const SHAPE_PAD = 6
const NONE_PX = 18           // the dashed square that stands for an item with no size known
const ELLIPSE_RATIO = 0.18   // a cylinder's top as an ellipse: its height over its width
const SHAPE_FILL = '#64748b'
const rgbCss = (c: number[] | null | undefined, fallback: string) => c ? `rgb(${c.map(v => Math.round(v * 255)).join(',')})` : fallback

/** An item's outline from the side, to `scale` metres across the square (so a collection's shapes compare). An
 *  item with no size known keeps its square (a dashed mark, "no size"): the cards of a collection stay in line. */
export function ShapeView({ block, scale }: { block: Block | null; scale?: number }) {
  const v = block && sideView(block.primitive, block.dims)
  if (!block || !v) return <svg className="bz-shape none" viewBox={`0 0 ${SHAPE_PX} ${SHAPE_PX}`} role="img" aria-label="no size known">
    <rect x={SHAPE_PX / 2 - NONE_PX / 2} y={SHAPE_PX / 2 - NONE_PX / 2 - 5} width={NONE_PX} height={NONE_PX} rx={3} />
    <text x={SHAPE_PX / 2} y={SHAPE_PX / 2 + NONE_PX / 2 + 6}>no size</text>
  </svg>
  const k = (SHAPE_PX - 2 * SHAPE_PAD) / (scale || Math.max(v.w, v.h)), w = v.w * k, h = v.h * k
  const x = (SHAPE_PX - w) / 2, y = SHAPE_PX - SHAPE_PAD - h, fill = rgbCss(block.rgb, SHAPE_FILL), ry = w * ELLIPSE_RATIO / 2
  return <svg className="bz-shape" viewBox={`0 0 ${SHAPE_PX} ${SHAPE_PX}`} role="img"
    aria-label={`${block.primitive} ${(block.dims || []).map(d => Math.round(d * 1000)).join(' x ')} mm`}>
    <line x1={SHAPE_PAD / 2} x2={SHAPE_PX - SHAPE_PAD / 2} y1={SHAPE_PX - SHAPE_PAD} y2={SHAPE_PX - SHAPE_PAD} className="bz-ground" />
    {block.primitive === 'sphere' ? <circle cx={SHAPE_PX / 2} cy={y + h / 2} r={w / 2} fill={fill} />
      : block.primitive === 'cylinder' ? <>
        <rect x={x} y={y} width={w} height={h} fill={fill} />
        <ellipse cx={SHAPE_PX / 2} cy={y + h} rx={w / 2} ry={ry} fill={fill} />
        <ellipse cx={SHAPE_PX / 2} cy={y} rx={w / 2} ry={ry} fill={fill} className="bz-top" />
      </> : <rect x={x} y={y} width={w} height={h} fill={fill} rx={1} />}
  </svg>
}
const Shape = ({ block }: Props) => <ShapeView block={block} />

const PLAN_MARGIN_M = 0.08   // around a plan's contents
const PLAN_PX_PER_M = 190    // drawn size
const PLAN_LABEL_M = 0.03    // item label size, in metres (it scales with the drawing)
const ROBOT_MARK_M = 0.05

/** A table from above. The robot's frame: x forward (up on the page), y left (left on the page). */
function PlanView({ plan, bounds }: { plan: Plan; bounds: Bounds }) {
  const W = bounds.y1 - bounds.y0, H = bounds.x1 - bounds.x0
  const P = (x: number, y: number): [number, number] => [bounds.y1 - y, bounds.x1 - x]  // metres -> page (viewBox in metres)
  const poly = (pts: [number, number][]) => pts.map(([x, y]) => P(x, y).join(',')).join(' ')
  const robot = bounds.x0 <= 0 && 0 <= bounds.x1 && bounds.y0 <= 0 && 0 <= bounds.y1
  return <figure className={'bz-plan ' + (plan.ok === false ? 'bad' : plan.ok ? 'ok' : '')}>
    <svg viewBox={`0 0 ${W} ${H}`} width={W * PLAN_PX_PER_M} height={H * PLAN_PX_PER_M} role="img" aria-label={`${plan.title}: the table from above`}>
      <polygon points={poly(corners(plan.table))} className="bz-plan-table" />
      {plan.obstacles.map(o => <polygon key={o.name} points={poly(corners(o))} className="bz-plan-obst"><title>{o.name}</title></polygon>)}
      <polygon points={poly(corners(plan.bin))} className="bz-plan-bin"><title>bin ({plan.bin.on_table ? 'on the table' : 'on the floor'})</title></polygon>
      {plan.items.map(it => {
        const [cx, cy] = P(it.x, it.y), fill = rgbCss(it.rgb, SHAPE_FILL), cls = 'bz-plan-item' + (it.task ? ' task' : '')
        const tip = <title>{`${it.name} (${it.kind})${it.task ? '' : ': not a task item'}`}</title>
        return <g key={it.name}>
          {it.shape === 'cylinder' ? <circle cx={cx} cy={cy} r={it.dims[0]} fill={fill} className={cls}>{tip}</circle>
            : <polygon points={poly(corners({ x: it.x, y: it.y, size: [it.dims[0], it.dims[1]], yaw: it.yaw }))} fill={fill} className={cls}>{tip}</polygon>}
          <text x={cx} y={cy - Math.max(...it.dims.slice(0, 2)) - PLAN_LABEL_M / 3} fontSize={PLAN_LABEL_M} className={'bz-plan-label' + (it.task ? ' task' : '')}>{it.name}</text>
        </g>
      })}
      {robot && <polygon points={poly([[ROBOT_MARK_M, 0], [-ROBOT_MARK_M / 2, ROBOT_MARK_M / 2], [-ROBOT_MARK_M / 2, -ROBOT_MARK_M / 2]])} className="bz-plan-robot"><title>the robot's base, facing up</title></polygon>}
    </svg>
    <figcaption><b>{plan.title}</b> {plan.ok == null ? '' : plan.ok ? 'stands' : 'does not stand'} · table {Math.round(plan.table.height * 100)} cm high
      {plan.problems.map((p, i) => <div key={i} className="bz-problem">{p}</div>)}</figcaption>
  </figure>
}
function Plans({ block }: Props) {
  const plans = block.plans || [], bounds = unionBounds(plans.map(p => planBounds(p, PLAN_MARGIN_M)))
  if (!bounds) return <div className="hint">no tables</div>
  return <div className="bz-plans">
    {plans.map(p => <PlanView key={p.title} plan={p} bounds={bounds} />)}
    <div className="hint bz-legend"><span className="bz-key table" />table <span className="bz-key bin" />bin <span className="bz-key task" />task item (bright outline) <span className="bz-key clutter" />other item{block.frame ? ` · ${block.frame}` : ''}</div>
  </div>
}

const TRACE_W = 100, TRACE_H = 22   // the trace's viewBox (stretched to the strip's width)
const PHASE_IDLE = 'var(--pend)'    // a frame with no phase name

function EpisodeRow({ e, colour, span }: { e: Episode; colour: (key: string) => string; span: number }) {
  const total = e.duration_s || 0, all = e.series.flatMap(s => s.points.map(p => p[1]))
  const lo = Math.min(...all), hi = Math.max(...all), y = (v: number) => hi > lo ? TRACE_H - (v - lo) / (hi - lo) * TRACE_H : TRACE_H / 2
  return <div className="bz-ep">
    <div className="bz-ep-head" title={e.task}><Dot state={e.ok ? 'ok' : e.ok === false ? 'failed' : ''} /><b>{e.title}</b><span className="bz-ep-label">{e.label}</span><span className="num">{total.toFixed(1)} s</span></div>
    <div className="bz-ep-body" style={{ width: `${span ? Math.max(total / span, 0) * 100 : 100}%` }}>
      <div className="bz-phases">{e.phases.map((p, i) => <i key={i} style={{ flexGrow: Math.max(p.t1 - p.t0, 0), background: p.key ? colour(p.key) : PHASE_IDLE }}
        title={`${p.name || 'no phase'}: ${p.t0.toFixed(1)} to ${p.t1.toFixed(1)} s`} />)}</div>
      {all.length > 0 && total > 0 && <svg className="bz-trace" viewBox={`0 0 ${TRACE_W} ${TRACE_H}`} preserveAspectRatio="none">
        {e.series.map((s, k) => <polyline key={s.name} points={s.points.map(([t, v]) => `${t / total * TRACE_W},${y(v)}`).join(' ')} className={'bz-line s' + k}><title>{s.name}</title></polyline>)}
      </svg>}
    </div>
  </div>
}
/** Episodes on one time axis: each one's phases as a strip, its traces under it; the legend names the phases once. */
function Episodes({ block }: Props) {
  const eps = block.episodes || [], keys = phaseKeys(eps), span = Math.max(0, ...eps.map(e => e.duration_s))
  const colour = (key: string) => PALETTE[keys.indexOf(key) % PALETTE.length]
  if (!eps.length) return <div className="hint">no episodes</div>
  return <div className="bz-eps">
    {eps.map(e => <EpisodeRow key={e.title} e={e} colour={colour} span={span} />)}
    <div className="hint bz-legend">{keys.map(k => <span key={k}><span className="bz-key" style={{ background: colour(k) }} />{k}</span>)}
      {eps[0].series.map((s, k) => <span key={s.name}><span className={'bz-key line s' + k} />{s.name}</span>)}</div>
  </div>
}

/** kind -> how it is drawn. A block of any other kind is shown as JSON. */
export const RENDERERS: Record<string, (p: Props) => JSX.Element> = {
  kv: Kv, bars: Bars, table: Table, text: Text, json: Json, image: Image, video: Video, lazy: Lazy, shape: Shape, plans: Plans, episodes: Episodes,
}
/** Kinds that are pictures: given the full width, and shown before the tables. */
export const WIDE = new Set(['image', 'video', 'lazy', 'plans', 'episodes', 'table', 'text', 'json'])
/** Kinds folded until asked for (long, rarely the point). */
const FOLDED = new Set(['json', 'text'])

export function BlockBody({ block, links }: Props) {
  const R = RENDERERS[block.kind] || Json
  return <R block={block} links={links} />
}

/** A block with its title and where it came from. */
export function BlockView({ block, links }: Props) {
  const [open, setOpen] = useState(!FOLDED.has(block.kind))
  return<section className={'bz-block ' + block.kind + (WIDE.has(block.kind) ? ' wide' : '')}>
    <h4>
      {FOLDED.has(block.kind) ? <button className="bz-fold" onClick={() => setOpen(v => !v)} aria-expanded={open}>{open ? '▾' : '▸'} {block.title || block.kind}</button> : <span>{block.title || block.kind}</span>}
      {block.source && <small title="The file this comes from">{block.source}</small>}
    </h4>
    {open && <BlockBody block={block} links={links} />}
  </section>
}

export function BlockList({ blocks, links }: { blocks: Block[]; links?: Links }) {
  return <div className="bz-blocks">{blocks.map((b, i) => <BlockView key={`${i}:${b.kind}:${b.title}`} block={b} links={links} />)}</div>
}
