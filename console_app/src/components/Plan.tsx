/* Plan: what the robot believed and did on a run (every job's logs: $ROPLAY_DATA/a1, a4, b2, calib, ping_pong; newest first): the scene
   it built (also drawn in the 3D Sim around the live robot), what it heard and decided, each pick
   rehearsed in the twin before the real arm, and the safety receipt. Read-only: the planned arm path
   and Approve come once the table job writes them (docs/console_plan.md, stage 4 step 2). */
import { Fragment, useEffect, useState } from 'react'
import { robotView, type RunScene } from '../robot3d'
import { prefs, useStore } from '../store'
import { homeAfter, normRun, realVerdict, runUrl, type RealOut } from '../planview'
import { Pane } from './util'
import { ArmNow } from './ArmNow'

interface RunEntry { name: string; dir?: string; size: number; mtime: number; traj?: string }
interface Step { say?: string; tool?: string | null; args?: Record<string, unknown>; status?: string; result?: string }
interface Run {
  t?: string; persona?: string; real?: boolean; scene?: RunScene; lines?: string[]
  turns?: { heard: string; interruptions?: string[]; steps?: Step[] }[]
  rehearsals?: { item: string; ok: boolean; why: string; hits?: unknown[]; summary?: string }[]
  real_out?: RealOut
  wall_s?: number; [k: string]: unknown
}

export const label = (n: string) => {  // a4/20261202_114817_real.json -> a4 · 12-02 11:48 · real
  const i = n.lastIndexOf('/'), dir = i >= 0 ? n.slice(0, n.indexOf('/')) + ' · ' : '', f = n.slice(i + 1)
  const m = f.match(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)_?(.*)\.json$/)
  return dir + (m ? `${m[2]}-${m[3]} ${m[4]}:${m[5]}${m[7] ? ' · ' + m[7].replace(/_/g, ' ') : ''}` : n.slice(dir ? n.indexOf('/') + 1 : 0))
}
const norm = (x: any, name: string): Run => normRun(x, name)
const args = (a?: Record<string, unknown>) => Object.entries(a || {}).map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`).join(', ')

export function Plan() {
  const [runs, setRuns] = useState<RunEntry[] | null>(null)
  const [pick, setPick] = useState<string | null>(null)  // null: follow the newest
  const [run, setRun] = useState<Run | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [show3d, setShow3d] = useState<boolean>(() => prefs.get('planScene', true))
  const armOn = useStore(s => !!s.arm && s.arm.alive !== false)
  const name = pick || runs?.[0]?.name || null

  useEffect(() => {  // the list, every 5 s while on screen: a new run shows up by itself
    let live = true
    const load = () => fetch('/runs').then(r => r.json()).then((x: RunEntry[]) => { if (live) { setRuns(x.filter(r => r.name.endsWith('.json'))); setErr(null) } }).catch(e => live && setErr(String(e)))
    load(); const t = setInterval(load, 5000)
    return () => { live = false; clearInterval(t) }
  }, [])
  const stamp = runs?.find(r => r.name === name)?.mtime
  useEffect(() => {
    if (!name) { setRun(null); return }
    let live = true
    fetch(runUrl(name)).then(r => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.json() })
      .then(x => live && setRun(norm(x, name))).catch(e => live && setErr(String(e)))
    return () => { live = false }
  }, [name, stamp])
  useEffect(() => { robotView.setScene(show3d && run?.scene ? run.scene : null) }, [run, show3d])
  useEffect(() => () => robotView.setScene(null), [])

  const notice = err ? { title: 'Runs not readable', text: err, kind: 'err' as const }
    : !runs ? { title: 'Loading runs…' }
    : !runs.length && !armOn ? { title: 'No runs yet', text: 'A run (pick_place, Go live with the table job, talk_table.py, …) writes its log to $ROPLAY_DATA/a1, a4, …; it shows here by itself.' } : null
  const sc = run?.scene, ro = run?.real_out, s = ro?.safety
  return (
    <Pane id="p-plan" title="Plan" notice={notice} tools={<>
      <select className="runsel" value={pick || ''} onChange={e => setPick(e.target.value || null)} aria-label="Run" title="Which run: the newest by default">
        <option value="">newest{runs?.[0] ? ': ' + label(runs[0].name) : ''}</option>
        {(runs || []).map(r => <option key={r.name} value={r.name}>{label(r.name)}</option>)}</select>
      <button className={'tg hit' + (show3d ? ' on' : '')} onClick={() => { setShow3d(!show3d); prefs.set('planScene', !show3d) }} title="Draw this run's table, bin and items in the 3D Sim">Scene in 3D</button>
    </>}>
      {(run || armOn) && <div className="plan">
        <ArmNow />
        {run && <>
        <div className="plhead">
          <span className={'tagp ' + (run.real ? 'bad' : '')}>{run.real ? 'real arm' : 'twin'}</span>
          {run.persona && <span className="tagp">{run.persona}</span>}
          <span className="hint mono">{run.t || label(name!)}{run.wall_s ? ` · ${run.wall_s.toFixed(0)} s` : ''}</span>
        </div>

        <div className="hsec"><h4>What it believed<small>{sc?.items?.length ?? 0} items</small></h4>
          {sc ? <table className="tbl"><tbody>
            <tr><th>Thing</th><th>Where (m, ahead / left)</th><th>Size (cm)</th></tr>
            {sc.table && <tr><td>table</td><td className="m">edge {sc.table.near_x.toFixed(2)} · top {sc.table.height.toFixed(2)} high</td><td className="m">{(sc.table.depth * 100).toFixed(0)} × {(sc.table.length * 100).toFixed(0)}</td></tr>}
            {sc.bin && <tr><td>bin</td><td className="m">{sc.bin.x.toFixed(2)}, {sc.bin.y.toFixed(2)}</td><td className="m">{sc.bin.size.map(v => (v * 100).toFixed(0)).join(' × ')}</td></tr>}
            {(sc.obstacles || []).length > 0 && <tr><td>obstacles</td><td className="m" colSpan={2}>{sc.obstacles!.length} boxes from depth (walls, floor things, table left out) · drawn in 3D Sim → Plan view</td></tr>}
            {(sc.items || []).map(it => <tr key={it.name}><td><span className="swatch" style={{ background: it.rgba ? `rgb(${it.rgba.slice(0, 3).map(v => Math.round(v * 255)).join(',')})` : 'var(--faint)' }} />{it.kind || it.name}</td>
              <td className="m">{it.x.toFixed(2)}, {it.y.toFixed(2)}</td><td className="m">{it.shape === 'cylinder' ? `⌀${(it.dims[0] * 200).toFixed(1)} × ${(it.dims[1] * 100).toFixed(1)}` : it.dims.map(v => (v * 100).toFixed(1)).join(' × ')}</td></tr>)}
          </tbody></table> : <span className="hint">This run logged no scene.</span>}</div>

        {(run.rehearsals || []).length > 0 && <div className="hsec"><h4>Rehearsed in the twin first<small>{run.rehearsals!.filter(r => r.ok).length} of {run.rehearsals!.length} passed</small></h4>
          {run.rehearsals!.map((r, i) => <div key={i} className={'reh ' + (r.ok ? 'ok' : 'bad')}><b>{r.ok ? 'PASS' : 'FAIL'}</b><span>{r.item}</span><em>{r.why}{(r.hits || []).length ? ` · touched: ${(r.hits || []).map(h => Array.isArray(h) ? h.join(' | ') : String(h)).join(', ')}` : ''}</em></div>)}</div>}

        {(run.turns || []).length > 0 && <div className="hsec"><h4>What it heard and did<small>{run.turns!.length} turns</small></h4>
          {run.turns!.map((t, i) => <div key={i} className="turn">
            <div className="heardq">“{t.heard}”{(t.interruptions || []).map((x, j) => <span key={j} className="tagp" title="Said while the robot was acting">then: “{x}”</span>)}</div>
            {(t.steps || []).map((st, j) => <Fragment key={j}>
              {st.tool && <div className={'step ' + (st.status || '')}><span className="mono">{st.tool}({args(st.args)})</span><b>{st.status}</b><em>{st.result}</em></div>}
              {st.say && (j === 0 || st.say !== t.steps![j - 1].say) && <div className="said">“{st.say}”</div>}
            </Fragment>)}
          </div>)}</div>}

        {ro && <div className="hsec"><h4>Real run<small>{realVerdict(ro)}</small></h4><div className="dkv">
          <span>Verdict</span><b className={'m ' + (ro.ok ? '' : 'bad')}>{realVerdict(ro)}{ro.ok ? ' · the motions finished; nothing looked at the bin yet' : ''}</b>
          {ro.why && <><span>Why</span><b className="m">{ro.why}</b></>}
          {ro.held_for_operator && <><span>Held</span><b className="m">for the operator{ro.no_recover ? ` (${ro.no_recover})` : ''}</b></>}
          <span>Arm home after</span><b className="m">{homeAfter(ro)}</b>
        </div></div>}

        {s && <div className="hsec"><h4>{ro?.safety_live ? 'Safety so far' : 'Safety receipt'}<small>{ro?.safety_live ? `live, after each tool · ${(s.violations || []).length} refused` : s.ok ? 'OK' : 'NOT OK'}</small></h4><div className="dkv">
          <span>Top arm speed asked</span><b className="m">{s.requested_top_speed_rad_s?.toFixed(3) ?? '—'} rad/s of {s.speed_cap_rad_s?.toFixed(3)} allowed (sent {s.top_speed_rad_s?.toFixed(3)})</b>
          <span>Ticks shortened</span><b className="m">{s.clipped_ticks ?? '—'}</b>
          <span>Off the planned path</span><b className="m">{s.plan_gap_max_mrad != null ? `${s.plan_gap_max_mrad} mrad at most` : '—'}{s.tube_rad != null ? ` · rehearsed tube ${(s.tube_rad * 1e3).toFixed(0)} mrad, nearest ${s.tube_max_mrad} mrad` : ''}</b>
          <span>Commands checked</span><b className="m">{s.commands_checked} · {(s.violations || []).length} refused</b>
          {(s.violations || []).length > 0 && <><span>Refused</span><b className="m">{(s.violations || []).map(String).join(' · ')}</b></>}
          <span>Stops</span><b className="m">{(s.stops || []).length ? JSON.stringify(s.stops) : 'none'}</b>
          {!ro?.safety_live && <><span>Health after</span><b className="m">{(s.health_after || []).length ? s.health_after!.join('; ') : 'OK'}</b></>}
          {ro?.safety_live && <><span>So far</span><b className="m">{s.ticks ?? '—'} ticks · {s.ticks_near_watchdog ?? 0} near the watchdog · {(s.rejoins || []).length} RESUME rejoins (the full receipt comes when the session ends)</b></>}
        </div></div>}

        <div className="note">{name?.startsWith('a1/') || name?.startsWith('a4/picks/') ? 'Replay the rehearsed (and real) arm path: 3D Sim → Plan view.' : 'Each real pick\'s rehearsed path (a4/picks) replays as a ghost in 3D Sim → Plan view; Approve comes later.'}</div>
        </>}
      </div>}
    </Pane>
  )
}
