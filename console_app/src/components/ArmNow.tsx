/* The real arm now (Plan pane, top): its state, the tracking strip while it moves and the hand. From the arm process's
   own live status (arm.ts; roplay/runtime/g2/arm_status.py). Read-only: nothing here commands the arm. */
import { useStore } from '../store'
import { armState, handRows, trackRows, type Row } from '../arm'
import { MODE_TEXT } from '../speed'

function Rows({ rows }: { rows: Row[] }) {
  return <div className="armrows">{rows.map(r => <div key={r.k} className={'armrow ' + r.level} title={r.title}>
    <span>{r.label}</span><b className="m">{r.value}</b>
    {r.frac != null ? <i className="armbar"><i style={{ width: (r.frac * 100).toFixed(1) + '%' }} /></i> : <i />}
  </div>)}</div>
}

export function ArmNow() {
  const a = useStore(s => s.arm), replay = useStore(s => s.replay)
  if (replay || a === undefined) return null
  const st = armState(a)
  if (!a || a.alive === false) return <div className="hsec armnow"><h4>Arm now<small>{st.word}</small></h4>
    <span className="hint">{st.title}. The live strip and the hand show while a real-arm session runs.</span></div>
  const sp = a.speed || {}
  return <div className="hsec armnow">
    <h4>Arm now<small><span className={'tagp ' + (st.level === 'warn' ? 'warnt' : st.word === 'moving' ? 'live' : '')} title={st.title}>{st.word}</span>
      {' '}{MODE_TEXT[sp.mode || ''] || sp.mode} {sp.cap_rad_s?.toFixed(2)} rad/s{a.age_s != null ? ` · ${a.age_s < 10 ? a.age_s.toFixed(1) : Math.round(a.age_s)} s ago` : ''}</small></h4>
    <Rows rows={trackRows(a)} />
    <h4>Hand</h4>
    <Rows rows={handRows(a)} />
  </div>
}
