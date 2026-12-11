/* Small visuals for v3: an arc gauge, a sparkline, a state dot, item state icons. No text beyond a number;
   the words are in the title (hover). */
import type { ItemState } from './items'

/** A 240° arc: value against max, warn / bad marks, the worst-so-far as a tick. */
export function Gauge({ v, max, worst, warn = 0.5, bad = 0.8, label, unit, title, size = 64 }: {
  v: number | null | undefined; max: number | null | undefined; worst?: number | null; warn?: number; bad?: number; label: string; unit?: string; title?: string; size?: number
}) {
  const R = size / 2 - 5, cx = size / 2, cy = size / 2 + 4, A0 = -210, A1 = 30
  const f = max && v != null ? Math.max(0, Math.min(1, v / max)) : 0, fw = max && worst != null ? Math.max(0, Math.min(1, worst / max)) : null
  const pt = (a: number, r = R) => [cx + r * Math.cos(a * Math.PI / 180), cy + r * Math.sin(a * Math.PI / 180)]
  const arc = (a: number, b: number) => { const [x0, y0] = pt(a), [x1, y1] = pt(b); return `M${x0} ${y0} A${R} ${R} 0 ${b - a > 180 ? 1 : 0} 1 ${x1} ${y1}` }
  const lvl = Math.max(f, fw ?? 0) >= bad ? 'bad' : Math.max(f, fw ?? 0) >= warn ? 'warn' : 'ok'
  const a = A0 + (A1 - A0) * f
  return <div className={'g3 ' + lvl} title={title}>
    <svg width={size} height={size * 0.8} viewBox={`0 0 ${size} ${size * 0.8}`}>
      <path d={arc(A0, A1)} className="trk" />
      {max ? <path d={arc(A0, A0 + (A1 - A0) * warn)} className="zone ok" /> : null}
      {f > 0.002 && <path d={arc(A0, a)} className="val" />}
      {fw != null && fw > 0 && (() => { const [x0, y0] = pt(A0 + (A1 - A0) * fw, R - 5), [x1, y1] = pt(A0 + (A1 - A0) * fw, R + 4); return <line x1={x0} y1={y0} x2={x1} y2={y1} className="worst" /> })()}
      <text x={cx} y={cy + 1} className="num">{v == null ? '—' : v >= 10 ? v.toFixed(0) : v.toFixed(v >= 1 ? 1 : 2)}</text>
    </svg>
    <span className="gl">{label}{unit ? <small> {unit}</small> : null}</span>
  </div>
}

/** A sparkline of the last values (null = a gap), a dashed limit line. */
export function Spark({ data, limit, w = 120, h = 26, title, label, fmt }: { data: (number | null)[]; limit?: number | null; w?: number; h?: number; title?: string; label: string; fmt?: (v: number) => string }) {
  const vals = data.filter((v): v is number => v != null)
  const hi = Math.max(limit ?? 0, ...vals, 1e-9), last = vals.length ? vals[vals.length - 1] : null
  const X = (i: number) => data.length > 1 ? i / (data.length - 1) * w : w, Y = (v: number) => h - 2 - v / hi * (h - 4)
  let d = '', pen = false
  data.forEach((v, i) => { if (v == null) { pen = false; return } d += `${pen ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true })
  const over = limit != null && vals.some(v => v > limit)
  return <div className={'sp3' + (over ? ' bad' : '')} title={title}>
    <span className="sl">{label}</span>
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
      {limit != null && <line x1={0} x2={w} y1={Y(limit)} y2={Y(limit)} className="lim" />}
      <path d={d} className="ln" />
    </svg>
    <b className="num">{last == null ? '—' : fmt ? fmt(last) : last.toFixed(2)}</b>
  </div>
}

export const Dot = ({ state, title }: { state: string; title?: string }) => <i className={'d3 ' + state} title={title} />

/** An item's state as an icon: eye (seen), target (chosen), check-in-twin (rehearsed), hand (picking / held), bin, cross. */
export function ItemIcon({ s }: { s: ItemState }) {
  const p: Record<ItemState, JSX.Element> = {
    seen: <><path d="M2 8c2-3.5 10-3.5 12 0-2 3.5-10 3.5-12 0z" /><circle cx="8" cy="8" r="1.8" /></>,
    chosen: <><circle cx="8" cy="8" r="5.2" /><circle cx="8" cy="8" r="2" /></>,
    rehearsed: <><rect x="2.5" y="2.5" width="11" height="11" rx="2" strokeDasharray="2 1.6" /><path d="M5 8.2l2 2 4-4.4" /></>,
    picking: <><path d="M5 13V6.5a1.2 1.2 0 012.4 0V9M7.4 8.6V5a1.2 1.2 0 012.4 0v3.8M9.8 8.4V6a1.2 1.2 0 012.2 0v4.2c0 2-1.4 3-3.2 3H7.6C6.3 13.2 5 12.2 5 11" /></>,
    held: <><path d="M3 9.5c0-1 .8-1.8 1.8-1.8h6.4c1 0 1.8.8 1.8 1.8V12a1.5 1.5 0 01-1.5 1.5h-7A1.5 1.5 0 013 12z" /><path d="M5.2 7.7V4.5M10.8 7.7V4.5" /></>,
    binned: <><path d="M3.5 5.5h9l-1 8h-7z" /><path d="M2.5 5.5h11M6.3 3h3.4" /></>,
    failed: <><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" /></>,
  }
  return <svg className={'ic3 ' + s} viewBox="0 0 16 16" width="16" height="16">{p[s]}</svg>
}
