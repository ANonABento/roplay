/* Replay (no robot): browse everything a robot day saved, by time, and open one run -- the look, the
   rehearsal (grips tried, clearance per stage), the real run against its rehearsal with its safety
   receipt, the voice turns with their tool receipts, the grip outcome -- beside the look's image and the
   run's 3-D scene. Read-only; the server is `server.py --replay <dir>` (replay.py). */
import { Fragment, useEffect, useMemo, useState } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { gateFlags, runUrl, type GateFile, type TrajFile } from '../planview'
import { addSecs, byDay, clearanceRows, gripsFor, planNotes, safetyRows, stageGaps, stampText, summaryClearance, type Entry, type Grip, type Index } from '../replay'
import { prefs } from '../store'
import { JointChart, LookImage, Replay3D, type LookDetail } from './ReplayViews'
import { Pane } from './util'
import { StageBar } from './StageBar'

const KINDS: [Entry['kind'], string][] = [['pick', 'Picks'], ['voice', 'Voice'], ['look', 'Looks'], ['log', 'Logs']]
const j = (x: unknown) => typeof x === 'string' ? x : JSON.stringify(x)
const args = (a?: Record<string, unknown>) => Object.entries(a || {}).map(([k, v]) => `${k}=${j(v)}`).join(', ')
const mm = (m?: number) => m == null ? '—' : (m * 1000).toFixed(0)
const getJSON = (u: string) => fetch(u).then(r => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json() })

function Sec({ title, sub, children, open = true }: { title: string; sub?: React.ReactNode; children: React.ReactNode; open?: boolean }) {
  const [o, setO] = useState(open)
  return <div className="hsec"><h4><button onClick={() => setO(!o)}>{o ? '▾' : '▸'} {title}</button>{sub != null && <small>{sub}</small>}</h4>{o && children}</div>
}
const Verdict = ({ ok, children }: { ok: boolean | null | undefined; children: React.ReactNode }) => <span className={'pv-verdict ' + (ok ? 'ok' : ok === false ? 'bad' : '')}>{children}</span>

/* ---- the list ---------------------------------------------------------------------------------- */
function Browser({ index, sel, onSel }: { index: Index | null; sel: string | null; onSel: (e: Entry) => void }) {
  const [kinds, setKinds] = useState<string[]>(() => prefs.get('rp:kinds', ['pick', 'voice', 'look']))
  const [q, setQ] = useState('')
  const shown = useMemo(() => (index?.entries || []).filter(e => kinds.includes(e.kind) && (!q || (e.title + ' ' + e.name + ' ' + (e.item || '')).toLowerCase().includes(q.toLowerCase()))), [index, kinds, q])
  const tog = (k: string) => { const n = kinds.includes(k) ? kinds.filter(x => x !== k) : [...kinds, k]; setKinds(n); prefs.set('rp:kinds', n) }
  return <Pane id="p-rpbrowse" title="Saved runs" tools={<span className="hint mono">{shown.length}</span>}
    notice={!index ? { title: 'Reading the saved runs…' } : null}>
    <div className="rp-filter">
      <div className="seg">{KINDS.map(([k, l]) => <button key={k} className={kinds.includes(k) ? 'on' : ''} onClick={() => tog(k)}>{l} {index ? index.entries.filter(e => e.kind === k).length : ''}</button>)}</div>
      <input placeholder="filter (item, words, file)" value={q} onChange={e => setQ(e.target.value)} aria-label="Filter" />
    </div>
    <div className="rp-list">
      {byDay(shown).map(([day, es]) => <Fragment key={day}>
        <div className="rp-day lbl">{day}</div>
        {es.map(e => <button key={e.kind + e.name} className={'rp-row ' + e.kind + (sel === e.kind + e.name ? ' on' : '')} onClick={() => onSel(e)}>
          <span className="mono rp-t">{e.stamp ? stampText(e.stamp).slice(6) : '—'}</span>
          <span className={'rp-kind ' + e.kind}>{e.kind}</span>
          <span className="rp-title">{e.title}</span>
          {e.kind === 'pick' && <span className={'rp-dot ' + (e.real ? (e.real_ok ? 'ok' : 'bad') : e.rehearsal_ok ? 'ok' : 'bad')} title={e.real ? 'real run' : 'rehearsal only'}>{e.real ? 'R' : 'T'}</span>}
          {e.kind === 'voice' && (e.grips || []).length > 0 && <span className="rp-dot ok" title="grips logged">G</span>}
        </button>)}
      </Fragment>)}
    </div>
  </Pane>
}

/* ---- a pick_place run (a1) --------------------------------------------------------------------- */
function PickRun({ run, traj, entry, grips, look }: { run: any; traj: TrajFile | null; entry: Entry; grips: Grip[]; look: LookDetail | null }) {
  const reh = run.rehearsal || {}, real = run.real || null, cl = reh.clearance
  const rows = clearanceRows(cl), gaps = traj?.rehearsal && traj.real ? stageGaps(traj.rehearsal, traj.real) : null
  const tried = planNotes(reh.pick?.data?.plan_notes), drops = planNotes(reh.drop?.data?.plan_notes)
  const t0 = run.t || '', mine = t0 ? gripsFor(grips, run.item, t0, addSecs(t0, 600)) : []
  const nearCls = (v: { m: number } | undefined, gap: number) => v == null ? '' : v.m < gap ? 'bad' : v.m < gap * 2 ? 'warn' : ''
  return <>
    <div className="plhead">
      <span className="tagp acc">pick_place</span><span className={'tagp ' + (real ? 'bad' : '')}>{real ? 'real arm' : 'twin only'}</span>
      <span className="hint mono">{run.t} · {run.item} · {(run.arms || []).join(', ')} arm{run.torso ? ' · torso' : ''}</span>
    </div>
    <Sec title="The look" sub={entry.look ? stampText(entry.look) : 'no eyes look'}>
      <div className="dkv">
        <span>Scene</span><b className="m">{run.scene_file || '—'}</b>
        {look?.phrase && <><span>Asked / chose</span><b>“{look.phrase}” → {look.chosen}{look.result?.secs ? ` · ${look.result.secs} s` : ''}{look.result?.segmenter ? ` · ${look.result.segmenter}` : ''}</b></>}
        <span>Timing</span><div style={{ minWidth: 0 }}><StageBar look={look?.times} reh={reh.timing ? { plan_s: reh.timing.plan_s, rehearse_s: reh.timing.rehearse_s, total_s: reh.timing.wall_s, tries: reh.timing.tries } : null} /></div>
        {run.fresh_look && Object.entries(run.fresh_look).map(([k, v]: [string, any]) => <Fragment key={k}><span>Fresh look ({k.replace('_', ' ')})</span><b className={'m ' + (v?.ok ? '' : 'bad')}>{v?.why}</b></Fragment>)}
        <span>Scene items</span><b className="m">{(run.scene?.items || []).map((i: any) => `${i.name} ${i.shape} ${(i.dims || []).map((d: number) => (d * 100).toFixed(1)).join('×')} cm @ ${i.x.toFixed(3)}, ${i.y.toFixed(3)}`).join(' · ')}</b>
        <span>Obstacles</span><b className="m">{(run.scene?.obstacles || []).length} boxes{run.scene?.obstacle_note ? ` · ${run.scene.obstacle_note.points_unexplained} unexplained points · table clipped ${run.scene.obstacle_note.table_clipped || 'no'}` : ''}</b>
      </div>
    </Sec>
    <Sec title="Rehearsal (twin)" sub={<Verdict ok={reh.ok}>{reh.ok ? 'PASS' : 'FAIL'}: {reh.why}</Verdict>}>
      <div className="dkv">
        <span>Pick</span><b>{reh.pick?.status} · {reh.pick?.say} · {reh.pick?.data?.skill} · {reh.pick?.data?.plan_tried ?? '—'} plans tried</b>
        <span>Drop</span><b>{reh.drop?.status} · {reh.drop?.say}</b>
        <span>Home</span><b>{reh.home_ok ? 'yes' : 'no'}{reh.home_how ? ` · ${reh.home_how}` : ''}</b>
        <span>Twin time</span><b className="m">{reh.t_sim_s ?? '—'} s</b>
        {(reh.hits || []).length > 0 && <><span>Touched</span><b className="m bad">{reh.hits.map(j).join(' · ')}</b></>}
      </div>
      <table className="tbl"><tbody>
        <tr><th>Grip tried</th><th>Result</th><th>Why</th></tr>
        {(reh.grips || []).map((g: any, i: number) => <tr key={'g' + i}><td className="m">{g.grip}</td><td><Verdict ok={g.result === 'held'}>{g.result}</Verdict></td><td className="m">gap {mm(g.gap_m)} mm on {mm(g.item_width_m)} mm · grasp err {mm(g.grasp_err_m)} mm · {g.skill}</td></tr>)}
        {tried.map((p, i) => <tr key={i}><td className="m">{p.grip}</td><td><Verdict ok={false}>dropped</Verdict></td><td>{p.why}</td></tr>)}
        {drops.map((p, i) => <tr key={'d' + i}><td className="m">drop {p.grip}</td><td><Verdict ok={false}>dropped</Verdict></td><td>{p.why}</td></tr>)}
      </tbody></table>
      {(reh.grasp_log || []).length > 0 && <table className="tbl"><tbody><tr><th>Grasp check</th><th>Target (floor, m)</th><th>Measured</th><th>Error</th></tr>
        {reh.grasp_log.map((g: any, i: number) => <tr key={i}><td className="m">{g.kind} #{g.attempt}</td><td className="m">{j(g.target)}</td><td className="m">{j(g.measured)}</td><td className={'m ' + (g.ok ? '' : 'bad')}>{mm(g.err_m)} mm</td></tr>)}</tbody></table>}
      {(reh.physics?.fail_safe || []).length > 0 && <div className="hint">Physics: {reh.physics.fail_safe.join(' · ')}</div>}
    </Sec>
    {cl && <Sec title="Clearance report" sub={<Verdict ok={cl.ok}>{cl.n_violations ?? 0} violations · gaps {mm(cl.gap_m)} / {mm(cl.self_gap_m)} / {mm(cl.unseen_gap_m)} mm</Verdict>}>
      <table className="tbl"><tbody>
        <tr><th>Stage</th><th>World (mm, nearest pair)</th><th>Self</th><th>Unseen space</th></tr>
        {rows.map(r => <tr key={r.stage}><td className="m">{r.stage}</td>
          <td className={'m ' + nearCls(r.world, cl.gap_m)}>{r.world ? `${mm(r.world.m)} · ${r.world.pair}` : '—'}</td>
          <td className={'m ' + nearCls(r.self, cl.self_gap_m)}>{r.self ? `${mm(r.self.m)} · ${r.self.pair}` : '—'}</td>
          <td className={'m ' + nearCls(r.unseen, cl.unseen_gap_m || 0.0001)}>{r.unseen ? `${mm(r.unseen.m)} · ${r.unseen.pair.replace('|unseen space', '')}` : '—'}</td></tr>)}
      </tbody></table>
      {(cl.violations || []).length > 0 && <div className="note warn">{cl.violations.map(j).join(' · ')}</div>}
      <div className="hint">{cl.steps} physics steps, {cl.checks} checks, {cl.cost_s} s. {cl.unseen ? `Unseen ${cl.unseen.unseen_m3} m³ from ${(cl.unseen.views || []).join(', ')}; assumed free: ${cl.unseen.assumed_free}.` : ''}</div>
    </Sec>}
    {real && <Sec title="Real run" sub={<Verdict ok={real.ok}>{real.verdict || (real.ok ? 'done' : 'failed')}</Verdict>}>
      <div className="dkv">
        <span>Why</span><b>{real.why}</b>
        <span>Grip</span><b className="m">{real.grip || '—'}</b>
        <span>Pick</span><b>{real.pick?.status} · {real.pick?.say} · {real.pick?.data?.plan_tried ?? '—'} plan{(real.pick?.data?.plan_notes || []).length ? ` · ${real.pick.data.plan_notes.join(' · ')}` : ''}</b>
        <span>Drop</span><b>{real.drop?.status} · {real.drop?.say}</b>
        <span>Home</span><b>{real.home_ok ? 'yes' : 'no'}</b>
        <span>Wall time</span><b className="m">{real.wall_s} s</b>
        {(real.health_after || []).length > 0 && <><span>Health after</span><b className="bad">{real.health_after.join('; ')}</b></>}
      </div>
      {(real.grasp_log || []).length > 0 && <table className="tbl"><tbody><tr><th>Grasp check</th><th>Target</th><th>Measured</th><th>Error</th></tr>
        {real.grasp_log.map((g: any, i: number) => <tr key={i}><td className="m">{g.kind} #{g.attempt}</td><td className="m">{j(g.target)}</td><td className="m">{j(g.measured)}</td><td className={'m ' + (g.ok ? '' : 'bad')}>{mm(g.err_m)} mm</td></tr>)}</tbody></table>}
    </Sec>}
    {traj?.rehearsal && <Sec title="Real joints vs the rehearsed path" sub={gaps ? 'max arm-joint gap per stage' : 'rehearsal only'}>
      {gaps && <table className="tbl"><tbody><tr><th>Stage</th><th>Rehearsed s</th><th>Real s</th><th>Max gap (mrad)</th></tr>
        {gaps.map((g, i) => <tr key={i}><td className="m">{g.stage}</td><td className="m">{g.reh_s?.toFixed(2) ?? 'not rehearsed'}</td><td className="m">{g.real_s.toFixed(2)}</td>
          <td className={'m ' + ((g.max_mrad ?? 0) > 30 ? 'bad' : (g.max_mrad ?? 0) > 10 ? 'warn' : '')}>{g.max_mrad ?? '—'}{g.joint ? ` · ${g.joint.replace(/^idx\d+_/, '')}` : ''}</td></tr>)}</tbody></table>}
      <JointChart traj={traj} />
      {gaps && <div className="hint">Gap: each real sample's joint-space distance (arm joints) to the nearest point of the rehearsed path in that stage (up to the next stage, so the real retreat finds the rehearsed home leg); time-free, so a slower or waiting real stage doesn't count. Streamed stages read ~0; the live moves near the item can differ.</div>}
    </Sec>}
    {real?.safety && <Sec title="Safety receipt" sub={<Verdict ok={real.safety.ok}>{real.safety.ok ? 'OK' : 'NOT OK'}</Verdict>}><SafetyTable s={real.safety} /></Sec>}
    <Sec title="Grip outcome" sub={real ? (real.verdict || '') : 'no real run'}>
      <div className="dkv">
        <span>Twin</span><b>{(reh.grips || []).map((g: any) => `${g.grip}: ${g.result}`).join(' · ') || '—'}</b>
        <span>Real</span><b>{real ? `${real.verdict || (real.ok ? 'done' : 'failed')} · grasp error ${(real.grasp_log || []).map((g: any) => mm(g.err_m) + ' mm').join(', ') || '—'} · nothing looked into the bin after` : '—'}</b>
        <span>Logged grips</span><b className="m">{mine.length ? mine.map(g => `${g.t.slice(11)} ${g.grip} ${g.result}`).join(' · ') : 'none in a3/grips.jsonl'}</b>
      </div>
    </Sec>
  </>
}

function SafetyTable({ s }: { s: any }) {
  return <div className="dkv">{safetyRows(s).map(([k, v, bad]) => <Fragment key={k}><span>{k}</span><b className={'m ' + (bad ? 'bad' : '')}>{v}</b></Fragment>)}</div>
}

/* ---- a voice session (a4) ---------------------------------------------------------------------- */
function VoiceRun({ run, entry, onLook, lookSel, onLog }: { run: any; entry: Entry; onLook: (s: string) => void; lookSel: string | null; onLog: (n: string) => void }) {
  const out = run.out && typeof run.out === 'object' ? run.out : {}
  const looks: any[] = out.looks || []
  const events = useMemo(() => {
    const ev: { t: number; t1?: number; what: string; detail: string; ok?: boolean | null; look?: string | null }[] = []
    for (const r of run.receipts || []) ev.push({ t: r.t?.[0] ?? 0, t1: r.t?.[1], what: `${r.tool}(${args(r.args)})`, detail: r.say || '', ok: r.status === 'done' ? true : r.status ? false : null })
    for (const l of looks) { const s = (String(l.scene || '').match(/\/eyes\/(\d{8}_\d{6})\//) || [])[1]; ev.push({ t: l.t, what: `eyes: “${l.phrase}”`, detail: `${l.kind}${l.chosen ? ' → ' + l.chosen : ''} · ${l.why} · ${l.secs} s${l.adopted ? ' · adopted' : ''}`, ok: l.kind === 'chosen', look: s || null }) }
    for (const e of (run.safety_now || out.safety || {}).entries || []) ev.push({ t: e.t, what: `arm: ${e.kind}`, detail: `${e.how || ''}${e.start_off_mrad != null ? ` · started ${e.start_off_mrad} mrad off` : ''}` })
    return ev.sort((a, b) => a.t - b.t)
  }, [run, looks, out.safety])
  return <>
    <div className="plhead">
      <span className="tagp acc">voice session</span><span className={'tagp ' + (run.real ? 'bad' : '')}>{run.real ? 'real arm' : 'twin'}</span>
      {run.persona && <span className="tagp">{run.persona}</span>}
      <span className="hint mono">{run.t} → {stampText(entry.end)}{run.wall_s ? ` · ${run.wall_s} s` : ''}</span>
    </div>
    <Sec title="What it heard and did" sub={`${(run.turns || []).length} turns`}>
      {(run.turns || []).length === 0 && <span className="hint">No request heard in this session.</span>}
      {(run.turns || []).map((t: any, i: number) => <div key={i} className="turn">
        <div className="heardq">“{t.heard}”{(t.interruptions || []).map((x: string, k: number) => <span key={k} className="tagp">then: “{x}”</span>)}</div>
        {(t.steps || []).map((st: any, k: number) => <Fragment key={k}>
          {st.tool && <div className={'step ' + (st.status || '')}><span className="mono">{st.tool}({args(st.args)})</span><b>{st.status}</b><em>{st.result}</em></div>}
          {st.say && <div className="said">“{st.say}”</div>}
        </Fragment>)}
      </div>)}
    </Sec>
    <Sec title="Timeline" sub="s from the session's start">
      <table className="tbl"><tbody>
        {events.map((e, i) => <tr key={i} className={e.look && e.look === lookSel ? 'rp-hot' : ''}><td className="m">{e.t?.toFixed(1)}{e.t1 != null && e.t1 - e.t > 0.5 ? `–${e.t1.toFixed(1)}` : ''}</td>
          <td className="m">{e.what}</td><td className={e.ok === false ? 'bad' : ''}>{e.detail}{e.look && <button className="tg hit rp-mini" onClick={() => onLook(e.look!)}>show look</button>}</td></tr>)}
      </tbody></table>
    </Sec>
    {(run.rehearsals || []).length > 0 && <Sec title="Rehearsals (twin)" sub={`${run.rehearsals.filter((r: any) => r.ok).length} of ${run.rehearsals.length} passed`}>
      {run.rehearsals.map((r: any, i: number) => { const c = summaryClearance(r.summary); return <div key={i} className="rp-reh">
        <div className={'reh ' + (r.ok ? 'ok' : 'bad')}><b>{r.ok ? 'PASS' : 'FAIL'}</b><span>{r.item}{r.grip ? ` · ${r.grip}` : ''}{r.drop ? ` · ${r.drop}` : ''}</span><em>{r.why}{(r.hits || []).length ? ` · touched ${r.hits.map(j).join(', ')}` : ''}</em></div>
        {c.stages.length > 0 && <div className="rp-chips">{c.stages.map(([s, v]) => <span key={s} className={'tagp ' + (c.gap != null && v < c.gap ? 'bad' : '')} title="min clearance to the world, mm">{s} {v}</span>)}</div>}
        {(r.violations || []).length > 0 && <div className="note warn">{r.violations.map(j).join(' · ')}</div>}
      </div> })}
    </Sec>}
    <Sec title="Real arm" sub={out.why || (out.held_for_operator ? 'held for the operator' : out.home_error ? 'home: ' + out.home_error : out.home_ok ? 'home after: yes' : '')}>
      <div className="dkv">
        {out.why && <><span>Why</span><b>{out.why}</b></>}
        {out.held_for_operator && <><span>Held</span><b>for the operator</b></>}
        <span>Home after</span><b>{out.home_ok ? 'yes' : out.home_error ? `no: ${out.home_error}` : '—'}</b>
        {(run.holds || []).length > 0 && <><span>Holds</span><b className="m">{run.holds.map(j).join(' · ')}</b></>}
      </div>
      {(run.safety_now || out.safety) && <SafetyTable s={run.safety_now || out.safety} />}
    </Sec>
    <Sec title="Grip outcome" sub={(entry.grips || []).length ? `${entry.grips!.length} logged` : 'none logged'}>
      {(entry.grips || []).length ? <table className="tbl"><tbody><tr><th>When</th><th>Item</th><th>Grip</th><th>Result</th><th>Gap / width</th></tr>
        {entry.grips!.map((g, i) => <tr key={i}><td className="m">{g.t.slice(11)}</td><td className="m">{g.item}</td><td className="m">{g.grip}</td><td><Verdict ok={g.result === 'held'}>{g.result}</Verdict></td><td className="m">{mm(g.gap_m)} / {mm(g.item_width_m)} mm</td></tr>)}</tbody></table>
        : <span className="hint">The robot logged no grip (a3/grips.jsonl) while this session ran.</span>}
    </Sec>
    {(entry.logs || []).length > 0 && <Sec title="Logs" sub={`${entry.logs!.length}`}>
      <div className="rp-chips">{entry.logs!.map(n => <button key={n} className="tg hit" onClick={() => onLog(n)}>{n}</button>)}</div>
    </Sec>}
  </>
}

/* ---- an eyes look ------------------------------------------------------------------------------ */
function LookInfo({ look, index, onSel }: { look: LookDetail; index: Index | null; onSel: (e: Entry) => void }) {
  const r = look.result || {}, runs = (index?.entries || []).filter(e => e.kind === 'pick' && e.look === look.stamp)
  const used = (index?.entries || []).filter(e => e.kind === 'voice' && (e.looks || []).includes(look.stamp))
  return <>
    <div className="plhead"><span className="tagp acc">eyes look</span><span className="hint mono">{look.when}{r.secs ? ` · ${r.secs} s` : ''}</span></div>
    <Sec title="What it was asked and chose">
      <div className="dkv">
        <span>Asked</span><b>{look.phrase ? `“${look.phrase}”` : '—'}</b><span>Chose</span><b className="m">{look.chosen || '—'}</b>
        {r.segmenter && <><span>Segmenter</span><b className="m">{r.segmenter}</b></>}
        {r.vlm && <><span>VLM</span><b className="m">{r.vlm}</b></>}
        {look.look?.reading && <><span>Depth reading</span><b className="m">{j(look.look.reading)}</b></>}
        {look.error && <><span>Error</span><b className="bad">{look.error}</b></>}
      </div>
    </Sec>
    {look.scene && <Sec title="The scene it fitted" sub={`${(look.scene.items || []).length} items · ${(look.scene.obstacles || []).length} obstacles`}>
      <table className="tbl"><tbody><tr><th>Thing</th><th>Where (floor, m)</th><th>Size (cm)</th><th>Physics</th></tr>
        {look.scene.table && <tr><td>table</td><td className="m">edge {look.scene.table.near_x.toFixed(3)} · top {look.scene.table.height.toFixed(3)}</td><td className="m">{(look.scene.table.depth * 100).toFixed(0)} × {(look.scene.table.length * 100).toFixed(0)}</td><td className="m">near edge {look.scene.table.near_edge_seen ? 'seen' : 'not seen'}</td></tr>}
        {look.scene.bin && <tr><td>bin</td><td className="m">{look.scene.bin.x.toFixed(3)}, {look.scene.bin.y.toFixed(3)}</td><td className="m">{look.scene.bin.size.map((v: number) => (v * 100).toFixed(1)).join(' × ')}</td><td /></tr>}
        {(look.scene.items || []).map((it: any) => <tr key={it.name} className={it.name === look.chosen ? 'rp-hot' : ''}><td className="m">{it.name} {it.shape}</td><td className="m">{it.x.toFixed(3)}, {it.y.toFixed(3)}{it.yaw ? ` · ${(it.yaw * 57.3).toFixed(0)}°` : ''}</td>
          <td className="m">{(it.dims || []).map((v: number) => (v * 100).toFixed(1)).join(' × ')}</td><td className="m">{it.mass} kg · μ {it.friction} · {it.physics_source}</td></tr>)}
      </tbody></table>
      {(look.surfaces || []).length > 0 && <div className="hint">Surfaces: {look.surfaces!.map(s => `${s.label} ${s.height} m (${s.n_points} pts)`).join(' · ')}. Regions: {(look.regions || []).length}.</div>}
    </Sec>}
    <Sec title="Runs from this look" sub={`${runs.length} picks · ${used.length} voice sessions`}>
      <div className="rp-chips">{[...runs, ...used].map(e => <button key={e.name} className="tg hit" onClick={() => onSel(e)}>{e.kind} {stampText(e.stamp).slice(6)} · {e.title}</button>)}</div>
    </Sec>
  </>
}

function LogView({ name }: { name: string }) {
  const [txt, setTxt] = useState<string | null>(null)
  const [q, setQ] = useState('')
  useEffect(() => { setTxt(null); fetch('/replay/log/' + name).then(r => r.text()).then(setTxt).catch(e => setTxt(String(e))) }, [name])
  const lines = (txt || '').split('\n').filter(l => !q || l.toLowerCase().includes(q.toLowerCase()))
  return <div className="rp-log">
    <div className="rp-tools"><b className="mono">{name}</b><input placeholder="filter lines" value={q} onChange={e => setQ(e.target.value)} /><span className="hint">{lines.length} lines</span></div>
    <pre>{txt == null ? 'loading…' : lines.slice(0, 4000).join('\n')}</pre>
  </div>
}

/* ---- the screen --------------------------------------------------------------------------------- */
export function Replay() {
  const [index, setIndex] = useState<Index | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [sel, setSel] = useState<Entry | null>(null)
  const [run, setRun] = useState<any>(null)
  const [traj, setTraj] = useState<TrajFile | null>(null)
  const [gate, setGate] = useState<GateFile | null>(null)
  const [lookStamp, setLookStamp] = useState<string | null>(null)
  const [look, setLook] = useState<LookDetail | null>(null)
  const [log, setLog] = useState<string | null>(null)

  useEffect(() => { getJSON('/replay/index').then((x: Index) => { setIndex(x); const n = prefs.get<string | null>('rp:sel', null); const e = x.entries.find(e => e.kind + e.name === n); if (e) open(e) }).catch(e => setErr(String(e))) }, [])  // eslint-disable-line react-hooks/exhaustive-deps
  const open = (e: Entry) => {
    setSel(e); prefs.set('rp:sel', e.kind + e.name); setRun(null); setTraj(null); setGate(null); setLog(e.kind === 'log' ? e.name : null)
    setLookStamp(e.kind === 'look' ? e.name : e.kind === 'pick' ? e.look || null : e.kind === 'voice' ? (e.looks || []).slice(-1)[0] || null : null)
    if (e.kind === 'pick' || e.kind === 'voice') getJSON(runUrl(e.name)).then(setRun).catch(x => setErr(String(x)))
    if (e.traj) getJSON(runUrl(e.traj)).then(setTraj).catch(() => setTraj(null))
    if (e.gate) getJSON(runUrl(e.gate)).then(setGate).catch(() => setGate(null))
  }
  useEffect(() => {
    setLook(null)
    if (!lookStamp) return
    let live = true
    getJSON('/replay/look/' + lookStamp).then(x => live && setLook(x)).catch(() => {})
    return () => { live = false }
  }, [lookStamp])

  const scene = sel?.kind === 'pick' ? (run?.scene && typeof run.scene === 'object' ? run.scene : null) : look?.scene || (run?.scene && typeof run.scene === 'object' ? run.scene : null)
  const chosen = sel?.kind === 'pick' ? run?.item : look?.chosen || null
  const flags = useMemo(() => sel?.kind === 'pick' && run ? gateFlags(run) : { obstacles: [], unseen: false }, [sel, run])
  const still = (sel?.kind === 'pick' ? run?.start_joints : null) || look?.joints || index?.snaps.slice(-1)[0]?.joints || null
  return <div className="screen rp">
    <PanelGroup direction="horizontal" autoSaveId="v2-replay">
      <Panel defaultSize={20} minSize={14}><Browser index={index} sel={sel ? sel.kind + sel.name : null} onSel={open} /></Panel>
      <PanelResizeHandle className="gutter" />
      <Panel defaultSize={38} minSize={24}>
        <Pane id="p-rprun" title={sel ? (sel.kind === 'log' ? 'Log' : 'Run') : 'Run'} tools={sel && <span className="hint mono">{sel.name}</span>}
          notice={err ? { title: 'Not readable', text: err, kind: 'err' } : !sel ? { title: 'Pick a saved run', text: `Everything ${index?.root || 'the replay folder'} holds, by time: pick_place runs, voice sessions, eyes looks, logs.` } : null}>
          {sel && <div className="plan">
            {sel.kind === 'pick' && run && <PickRun run={run} traj={traj} entry={sel} grips={index?.grips || []} look={look} />}
            {sel.kind === 'voice' && run && <VoiceRun run={run} entry={sel} onLook={setLookStamp} lookSel={lookStamp} onLog={setLog} />}
            {sel.kind === 'look' && look && <LookInfo look={look} index={index} onSel={open} />}
            {sel.kind === 'look' && look && !look.scene && <div className="note warn">This look wrote no scene (the eyes failed): only its raw capture is here.</div>}
            {log && <LogView name={log} />}
          </div>}
        </Pane>
      </Panel>
      <PanelResizeHandle className="gutter" />
      <Panel defaultSize={42} minSize={24}>
        <PanelGroup direction="vertical" autoSaveId="v2-replay-right">
          <Panel defaultSize={42} minSize={20}>
            <Pane id="p-rplook" title="Look" tools={sel?.kind === 'voice' && (sel.looks || []).length > 0 ? <select className="runsel" value={lookStamp || ''} onChange={e => setLookStamp(e.target.value || null)} aria-label="Look">
              {[...new Set(sel.looks)].map(s => <option key={s} value={s}>{stampText(s)}</option>)}</select> : undefined}>
              <LookImage look={look} />
            </Pane>
          </Panel>
          <PanelResizeHandle className="gutter" />
          <Panel defaultSize={58} minSize={25}>
            <Pane id="p-rp3d" title="Plan view (3-D)">
              <Replay3D scene={scene} chosen={chosen} gate={gate} flags={flags} traj={traj} still={still} lookStamp={lookStamp} snaps={index?.snaps || []} />
            </Pane>
          </Panel>
        </PanelGroup>
      </Panel>
    </PanelGroup>
  </div>
}
