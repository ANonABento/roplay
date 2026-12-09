/* One look's time, stage by stage: capture, scene, segment, find, fit (the eyes), plan, rehearse (the twin
   rehearsal that followed), as a stacked bar with the seconds under it. A stage that wasn't logged shows "—". */
import { fmtS, slowest, stageSegs, total, type Rehearse, type Times } from '../lib/timing'

export function StageBar({ look, reh, compact }: { look: Times | null | undefined; reh?: Rehearse | null; compact?: boolean }) {
  const segs = stageSegs(look, reh), all = total(look, reh), top = slowest(segs)
  if (all == null) return <div className="stg none">no stage times logged for this look</div>
  return (
    <div className={'stg' + (compact ? ' compact' : '')} title={segs.map(s => `${s.k}: ${fmtS(s.s)}`).join('\n') + `\ntotal: ${fmtS(all)}`}>
      <div className="stg-bar" role="img" aria-label={`look timing, total ${fmtS(all)}`}>
        {segs.filter(s => s.frac > 0).map(s => <i key={s.k} className={'s-' + s.k} style={{ width: (s.frac * 100).toFixed(2) + '%' }} />)}
      </div>
      <div className="stg-nums">
        {segs.map(s => <span key={s.k} className={'s-' + s.k + (s.s == null ? ' nil' : '') + (top && s.k === top.k ? ' top' : '')}>
          <i />{s.k} <b>{fmtS(s.s)}</b></span>)}
        <span className="stg-total">total <b>{fmtS(all)}</b>{reh?.tries && reh.tries > 1 ? ` · ${reh.tries} tries` : ''}</span>
      </div>
    </div>
  )
}
