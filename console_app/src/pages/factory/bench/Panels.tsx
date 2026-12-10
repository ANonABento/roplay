/* The bench's control panel, one box per concern, the same shape each: a heading, the controls, the numbers.
   Space (empty / test scene / detected look), speed (class, time scale, what binds), the skill's own parameters,
   the person's boxes, the outcome of the shown run (and both runs side by side), Play on robot. */
import { useState } from 'react'
import { Seg } from '../../../ui/util'
import type { Check, ClassCaps, Limit, Look, Obstacle, ParamDecl, PlayState, Result, RunView, Scenes, SkillDetail } from './api'
import { LIMITS, clamp, fmt, speedAt, type LimitName } from './logic'

export type Space = 'empty' | 'test' | 'detected'
export interface Settings {
  space: Space; test: string; look: string | null; start: string | null; seed: number; item: string | null
  cls: string; timeScale: number | null; params: Record<string, number>; obstacles: Obstacle[]
}

export function Box({ title, note, children, tone }: { title: string; note?: React.ReactNode; children: React.ReactNode; tone?: string }) {
  return <section className={'bz-block bz-bench-box' + (tone ? ' ' + tone : '')}>
    <h4>{title}{note && <small>{note}</small>}</h4>
    {children}
  </section>
}
function Row({ k, children, title }: { k: string; children: React.ReactNode; title?: string }) {
  return <div className="bz-bench-row" title={title}><span className="bz-bench-k">{k}</span><span className="bz-bench-v">{children}</span></div>
}
const pill = (verdict: string) => <span className={'bz-pill ' + (verdict === 'pass' ? 'ok' : verdict === 'refused' ? 'warn' : verdict === 'running' ? 'run' : 'bad')}>{verdict.toUpperCase()}</span>

/* ---- space ------------------------------------------------------------------------------------------------ */
export function SpaceBox({ skill, scenes, s, set, items }: { skill: SkillDetail; scenes: Scenes; s: Settings; set: (p: Partial<Settings>) => void; items: string[] }) {
  const gesture = skill.kind === 'gesture'
  const spaces: [Space, string, string][] = gesture
    ? [['empty', 'Empty', `The empty scene (${scenes.empty}): the gesture as made, full size`], ['test', 'Test scene', 'A scene made as data (worlds.py)'],
      ['detected', 'Detected', 'What the robot perceived: an eyes look, as the world view shows it']]
    : [['test', 'Test table', 'A factory table kind and seed (tables.py)'], ['detected', 'Detected', 'What the robot perceived: an eyes look']]
  const look = scenes.looks.find(l => l.stamp === s.look)
  const tests = gesture ? scenes.gesture.filter(w => w.id !== scenes.empty) : scenes.action
  return <Box title="SPACE" note={s.space === 'detected' ? 'eyes look' : s.space === 'empty' ? 'nothing in reach' : 'made as data'}>
    <Seg value={s.space} options={spaces} onChange={v => set({ space: v })} />
    {s.space === 'test' && <Row k={gesture ? 'scene' : 'table'}>
      <select value={s.test} onChange={e => set({ test: e.target.value })}>{tests.map(w => <option key={w.id} value={w.id}>{w.id}</option>)}</select>
      <span className="hint">{tests.find(w => w.id === s.test)?.summary}</span></Row>}
    {s.space === 'detected' && (scenes.looks.length
      ? <Row k="look"><select value={s.look || ''} onChange={e => set({ look: e.target.value })}>{scenes.looks.map(l =>
          <option key={l.stamp} value={l.stamp}>{lookLabel(l)}</option>)}</select>
          {look && <span className="hint">{look.items?.length ?? 0} items · {look.obstacles ?? 0} obstacles{look.joints ? ' · robot pose recorded' : ''}</span>}</Row>
      : <p className="bz-reason warn">No eyes look in this console's data folder (eyes/&lt;stamp&gt;/scene.yaml). Take a look on the robot, or start the fake console with a saved one.</p>)}
    {gesture && <Row k="start pose">
      <select value={s.start || ''} onChange={e => set({ start: e.target.value || null })}>
        <option value="">{s.space === 'detected' && look?.joints ? 'as at the look' : scenes.default_start}</option>
        {s.space === 'detected' && look?.joints && <option value="look">look (the robot's joints then)</option>}
        {scenes.starts.map(x => <option key={x.id} value={x.id} title={x.summary}>{x.id}</option>)}
      </select></Row>}
    {!gesture && <>
      {s.space === 'test' && <Row k="seed"><input type="number" min={0} step={1} value={s.seed} onChange={e => set({ seed: Math.max(0, Math.round(+e.target.value || 0)), item: null })} /></Row>}
      <Row k="item"><select value={s.item || ''} onChange={e => set({ item: e.target.value || null })}>
        <option value="">{items.length ? `first task item (${items[0]})` : 'the first task item'}</option>
        {items.map(i => <option key={i} value={i}>{i}</option>)}</select></Row>
    </>}
  </Box>
}
const lookLabel = (l: Look) => `${l.stamp.replace(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/, '$2-$3 $4:$5:$6')}${l.said ? ' · ' + (l.said.match(/'([^']+)'/)?.[1] || '') : ''}`

/* ---- speed ------------------------------------------------------------------------------------------------ */
export function SpeedBox({ skill, s, set }: { skill: SkillDetail; s: Settings; set: (p: Partial<Settings>) => void }) {
  const info = skill.speed_info
  if (skill.kind !== 'gesture' || !info) return <Box title="SPEED" note="the planner's own">
    <p className="hint">A planned action is timed by its planner under the robot's own caps (near: 0.3 rad/s). No class or time scale applies.</p></Box>
  const classes = info.classes.filter(c => !c.error)
  const cls = classes.find(c => c.name === s.cls) || classes[0]
  const fastest = cls.fastest_time_scale, ts = s.timeScale ?? fastest
  const sp = speedAt(info, cls, ts)
  const lo = Math.max(0.25, fastest * 0.5), hi = fastest * 4, step = Math.max(0.01, +(fastest / 200).toPrecision(1))
  return <Box title="SPEED" note={cls.robot ? "the robot's caps" : 'twin only'}>
    <Seg value={cls.name} options={classes.map(c => [c.name, c.name, classTitle(c)] as [string, string, string])} onChange={v => set({ cls: v })} />
    {!cls.robot && <p className="bz-reason warn">{cls.name}: a twin what-if. The robot runs at its own caps (near); Play on robot needs a rehearsal at near.</p>}
    <Row k="time scale" title="How many times slower than the person's clip the whole gesture plays (every speed / f, every acceleration / f²)">
      <input type="range" min={lo} max={hi} step={step} value={clamp(ts, lo, hi)} onChange={e => set({ timeScale: +e.target.value })} />
      <input className="bz-bench-num" type="number" min={0.25} step={step} value={+ts.toFixed(3)} onChange={e => set({ timeScale: +e.target.value || null })} />
      <span className="hint">×</span>
      <button className="ghost" disabled={s.timeScale == null} onClick={() => set({ timeScale: null })} title="As fast as this class allows">fastest</button>
    </Row>
    <Row k="tape length">{fmt(sp.duration_s, 1)} s <span className="hint">(tape as made: {fmt(info.duration_s, 1)} s at {fmt(info.time_scale, 1)}× under {info.tape_class}; fastest here {fmt(fastest, 2)}×)</span></Row>
    <table className="bz-table bz-bench-limits"><thead><tr><th>limit</th><th className="num">cap</th><th className="num">reached</th><th className="num">ratio</th></tr></thead>
      <tbody>{LIMITS.map(([k, label, unit]) => {
        const l = sp.limits[k], binds = sp.binds === k, over = sp.over.includes(k)
        return <tr key={k} className={over ? 'bz-bench-over' : binds ? 'bz-bench-binds' : ''}>
          <td>{label}{binds && <b> binds</b>}{over && <b> over</b>}</td>
          <td className="num">{l.cap == null ? 'none' : `${fmt(l.cap, 3)} ${unit}`}</td>
          <td className="num">{l.reached == null ? '—' : fmt(l.reached, 3)}</td>
          <td className="num">{l.ratio == null ? '—' : fmt(l.ratio, 2)}</td></tr>
      })}</tbody></table>
    {overWords(sp.limits, cls).map(([tone, text]) => <p key={text} className={'bz-reason ' + tone}>{text}</p>)}
  </Box>
}
/** What happens to a tape over a limit, as the gesture skill and the guard act (roplay/factory/gesture/skill.py):
 *  a joint speed over what the twin refuses above, or a link speed over its limit, is refused whole before anything
 *  moves; over the planned share only, it plays; an acceleration over the class's is checked by nothing at run time. */
function overWords(l: Record<LimitName, Limit>, cls: ClassCaps): ['bad' | 'warn', string][] {
  const out: ['bad' | 'warn', string][] = []
  const v = l.speed.reached ?? 0
  if (v > cls.refused_above + 1e-9) out.push(['bad', `Joint speed ${fmt(v, 2)} rad/s is over the ${fmt(cls.refused_above, 2)} rad/s the ${cls.name} twin refuses above: the skill refuses it whole, nothing moves.`])
  else if ((l.speed.ratio ?? 0) > 1) out.push(['warn', `Joint speed over the planned share of the cap (${fmt(l.speed.ratio, 2)}), under the refusal line: it plays.`])
  if ((l.link.ratio ?? 0) > 1) out.push(['bad', `Link speed ${fmt(l.link.reached, 2)} m/s over the planned ${fmt(l.link.cap, 3)}: the skill refuses it above the class's link limit.`])
  if ((l.acc.ratio ?? 0) > 1) out.push(['warn', `Acceleration ${fmt(l.acc.reached, 2)} rad/s² over the class's ${fmt(l.acc.cap, 2)}: nothing checks it while it plays (the guard checks speed); the twin follows as it can.`])
  return out
}
const classTitle = (c: ClassCaps) => `${c.name}: joints ${fmt(Math.min(...c.vel), 3)} rad/s (refused above ${c.refused_above}), acc ${c.acc ?? 'none'}, link ${c.link ?? 'none'} m/s`

/* ---- the skill's own parameters (its declared `params`) ------------------------------------------------------- */
export function ParamsBox({ skill, s, set }: { skill: SkillDetail; s: Settings; set: (p: Partial<Settings>) => void }) {
  const decl = Object.entries(skill.params || {})
  return <Box title="PARAMETERS" note={decl.length ? `${decl.length} declared` : 'none declared'}>
    {!decl.length && <p className="hint">This skill declares no tunable parameters (manifest <code>params: {'{name: {min, max, default, step, unit, doc}}'}</code>).</p>}
    {decl.map(([k, d]) => <ParamRow key={k} name={k} d={d} v={s.params[k] ?? d.default} set={v => set({ params: { ...s.params, [k]: v } })} />)}
    {(skill.param_problems || []).map(p => <p key={p} className="bz-reason warn">{p}</p>)}
  </Box>
}
function ParamRow({ name, d, v, set }: { name: string; d: ParamDecl; v: number; set: (v: number) => void }) {
  const step = d.step || (d.max - d.min) / 100
  return <Row k={name} title={d.doc}>
    <input type="range" min={d.min} max={d.max} step={step} value={v} onChange={e => set(+e.target.value)} />
    <input className="bz-bench-num" type="number" min={d.min} max={d.max} step={step} value={v} onChange={e => set(clamp(+e.target.value, d.min, d.max))} />
    <span className="hint">{d.unit} <span title="default">({d.default})</span></span>
  </Row>
}

/* ---- the person's boxes ----------------------------------------------------------------------------------- */
const PRESETS: Record<string, Omit<Obstacle, 'name'>> = {
  box: { x: 0.5, y: -0.35, z: 0.9, size: [0.15, 0.15, 0.15] },          // a box about at the hands' height, right of centre
  pillar: { x: 0.35, y: -0.6, z: 0.8, size: [0.15, 0.15, 1.6] },        // floor to above the head, beside the right arm
}
export function BoxesBox({ s, set, fresh }: { s: Settings; set: (p: Partial<Settings>) => void; fresh: (stem: string) => string }) {
  const put = (k: number, p: Partial<Obstacle>) => set({ obstacles: s.obstacles.map((o, i) => i === k ? { ...o, ...p } : o) })
  return <Box title="OBSTACLES" note={`${s.obstacles.length} · drag in the view`}>
    <div className="bz-bench-tools">{Object.keys(PRESETS).map(k =>
      <button key={k} className="ghost" onClick={() => set({ obstacles: [...s.obstacles, { name: fresh(k), ...PRESETS[k] }] })}>+ {k}</button>)}
      <span className="hint">added to whichever space is shown</span></div>
    {s.obstacles.length > 0 && <table className="bz-table bz-bench-obs"><thead><tr><th>box</th><th>x</th><th>y</th><th>z</th><th>size x · y · z (m)</th><th /></tr></thead>
      <tbody>{s.obstacles.map((o, k) => <tr key={o.name}>
        <td>{o.name}</td>
        {(['x', 'y', 'z'] as const).map(a => <td key={a}><input className="bz-bench-num" type="number" step={0.01} value={+o[a].toFixed(3)} onChange={e => put(k, { [a]: +e.target.value })} /></td>)}
        <td>{o.size.map((v, i) => <input key={i} className="bz-bench-num" type="number" min={0.01} step={0.01} value={v}
          onChange={e => put(k, { size: o.size.map((w, j) => j === i ? Math.max(0.01, +e.target.value) : w) as [number, number, number] })} />)}</td>
        <td><button className="ghost" onClick={() => set({ obstacles: s.obstacles.filter((_, i) => i !== k) })} title="Remove">×</button></td>
      </tr>)}</tbody></table>}
  </Box>
}

/* ---- the outcome ------------------------------------------------------------------------------------------ */
export function OutcomeBox({ run, stale }: { run: RunView | null; stale: boolean }) {
  if (!run) return <Box title="OUTCOME"><p className="hint">No run in this space yet: Rehearse in twin.</p></Box>
  const r = run.result
  if (run.state === 'running') return <Box title="OUTCOME" tone="run" note="running"><p className="hint">{run.mode === 'scene' ? 'Building the scene…' :
    `Twin at ${fmt(run.progress.sim_s, 1)} s · ${run.progress.doing || 'starting'} · ${run.frames.n} frames`}</p></Box>
  if (run.state === 'error' || !r) return <Box title="OUTCOME" tone="bad"><p className="bz-reason bad">{run.error || 'no result'}</p></Box>
  if (r.mode === 'scene') return <Box title="OUTCOME"><p className="hint">Scene only (no run yet). Rehearse in twin to run the skill here.</p></Box>
  return <Box title="OUTCOME" tone={r.verdict === 'pass' ? 'ok' : r.verdict === 'refused' ? 'warn' : 'bad'} note={`run ${run.id.slice(0, 6)} · ${fmt(r.wall_s, 1)} s wall`}>
    <div className="bz-bench-verdict">{pill(r.verdict)}<span className="bz-reason">{r.say}</span></div>
    {stale && <p className="bz-reason warn">The settings changed since this run: what is shown is the run as it was.</p>}
    {(r.unsafe || []).map(u => <p key={u} className="bz-reason bad">{u}</p>)}
    {r.kind === 'gesture' ? <GestureNumbers r={r} /> : <ActionNumbers r={r} />}
  </Box>
}
function GestureNumbers({ r }: { r: Result }) {
  const t = r.times || {}, c = r.clearance, g = r.guard
  return <div className="bz-bench-rows">
    <Row k="scale">{r.scale == null ? 'refused' : `${fmt(r.scale * 100, 0)} %`} <span className="hint">(least {fmt((r.min_scale || 0) * 100, 0)} %{r.form ? ` · ${r.form}` : ''})</span></Row>
    {r.cause?.pair && <Row k="in the way">{r.cause.pair}: {fmt(r.cause.dist_mm, 1)} mm (needs {fmt(r.cause.need_mm, 1)}) on {r.cause.at}</Row>}
    <Row k="contacts">{r.contacts?.length ? r.contacts.join(', ') : 'none'} · clearance violations {r.clearance_violations ?? 0}</Row>
    {c && <Row k="closest">{c.min_gap_mm == null ? 'nothing within reach of a check' : `${fmt(c.min_gap_mm, 1)} mm`} <span className="hint">(gaps: {c.gap_mm} mm world, {c.self_gap_mm} mm self)</span></Row>}
    {g && <Row k="joint speed">{fmt(g.top_speed_rad_s, 3)} of {fmt(g.cap_rad_s, 2)} rad/s <span className="hint">({g.ticks} ticks{g.refused ? ' · refused: ' + g.refused : ''})</span></Row>}
    <Row k="binds">{r.timing.binds || '—'} at {fmt(r.timing.time_scale, 2)}× ({r.timing.class})</Row>
    <Row k="times">in {fmt(t.lead_in_s, 1)} s · gesture {fmt(t.clip_s, 1)} s · out {fmt(t.lead_out_s, 1)} s · all {fmt(t.played_s, 1)} s</Row>
    {(r.notes || []).map(n => <Row key={n} k="note">{n}</Row>)}
    {Object.keys(r.args || {}).length > 0 && <Row k="arguments">{Object.entries(r.args).map(([k, v]) => `${k}=${v}`).join(', ')}</Row>}
    {r.fit && r.fit.length > 1 && <details className="bz-files"><summary>fit: {r.fit.length} sizes tried</summary>
      <ul>{r.fit.map((f, i) => <li key={i}><span>{f.form} {fmt(f.scale * 100, 0)} %</span><span className="hint">{f.ok ? 'clear' : `${f.at}${f.pair ? ': ' + f.pair + ' ' + fmt(f.dist_mm, 1) + ' mm' : ''}`}</span></li>)}</ul></details>}
  </div>
}
function ActionNumbers({ r }: { r: Result }) {
  const st = r.stand?.step
  return <div className="bz-bench-rows">
    <Row k="outcome">{r.outcome}{r.why_not ? ` · ${r.why_not}` : ''}</Row>
    <Row k="item">{r.item} ({r.task})</Row>
    {r.rehearsal && <Row k="planner">{r.rehearsal.ok ? 'rehearsal passed' : 'rehearsal refused'}{r.rehearsal.grip ? ` · grip ${r.rehearsal.grip}` : ''} · {r.tries ?? 0} grips tried{r.rehearsal.wall_s != null ? ` · ${fmt(r.rehearsal.wall_s, 0)} s` : ''}</Row>}
    {r.cause && <Row k="cause">{r.cause.bound}{r.cause.hit ? ` · ${r.cause.hit}` : ''}{r.cause.label ? ` · ${r.cause.label}` : ''}</Row>}
    {r.stand && <Row k="stance">{st ? `step ${fmt(st.dx * 100, 0)} cm ahead, ${fmt(st.dy * 100, 0)} cm left, ${fmt(st.dyaw, 0)}° (${fmt((r.stand.dist_m || 0) * 100, 0)} cm): the rehearsal passes there` : r.stand.why || 'none found'}</Row>}
    {r.setup && <Row k="set up">{r.setup.ok ? 'ok' : r.setup.label}</Row>}
    {r.judge && <Row k="state check">{r.judge.ok ? 'passed' : String(r.judge.why || 'failed')}</Row>}
    {r.guard && <Row k="joint speed">{fmt(r.guard.top_speed_rad_s, 3)} of {fmt(r.guard.cap_rad_s, 2)} rad/s ({r.guard.ticks} ticks)</Row>}
    <Row k="times">played {fmt(r.times?.played_s, 1)} s · twin {fmt(r.sim_s, 1)} s</Row>
  </div>
}

/** The empty / test and the detected run of the same skill side by side (A / B). */
export function CompareBox({ runs }: { runs: [string, RunView | null][] }) {
  const done = runs.filter(([, r]) => r?.result?.mode === 'run') as [string, RunView][]
  if (done.length < 2) return null
  const rows: [string, (r: Result) => string][] = [
    ['verdict', r => r.verdict], ['scale', r => r.scale == null ? (r.kind === 'gesture' ? 'refused' : '—') : `${fmt(r.scale * 100, 0)} %`],
    ['cause', r => r.cause?.pair || r.cause?.hit || r.why_not || '—'], ['closest', r => r.clearance?.min_gap_mm == null ? '—' : `${fmt(r.clearance.min_gap_mm, 0)} mm`],
    ['played', r => `${fmt(r.times?.played_s, 1)} s`], ['binds', r => r.timing.binds || '—']]
  return <Box title="A / B" note="the same settings, each space">
    <table className="bz-table"><thead><tr><th />{done.map(([k]) => <th key={k}>{k}</th>)}</tr></thead>
      <tbody>{rows.map(([k, f]) => <tr key={k}><td>{k}</td>{done.map(([s, r]) => <td key={s}>{f(r.result!)}</td>)}</tr>)}</tbody></table>
  </Box>
}

/* ---- Play on robot -------------------------------------------------------------------------------------------- */
export function PlayBox({ play, same, lost, onPlay }: { play: PlayState | null; same: boolean; lost: boolean; onPlay: () => void }) {
  const [sure, setSure] = useState(false)
  const checks: Check[] = [{ name: 'this page', ok: same && !lost, why: lost ? 'the safety link is lost' : 'the settings differ from the shown run: rehearse these first' },
    ...(play?.checks || [{ name: 'rehearsed', ok: false, why: 'no twin rehearsal of these settings yet' }])]
  const ok = checks.every(c => c.ok)
  return <Box title="PLAY ON ROBOT" tone={ok ? 'warn' : undefined} note="the robot's own caps, the dead-man armed">
    <ul className="bz-bench-checks">{checks.map(c => <li key={c.name} className={c.ok ? 'ok' : 'bad'}><b>{c.ok ? '✓' : '✗'}</b> {c.name}{!c.ok && c.why && <span className="hint"> · {c.why}</span>}</li>)}</ul>
    <div className="bz-bench-tools">
      <label className="hint"><input type="checkbox" checked={sure} disabled={!ok} onChange={e => setSure(e.target.checked)} /> the space is clear and I am at the stop</label>
      <button className="bz-bench-play" disabled={!ok || !sure} onClick={() => { setSure(false); onPlay() }}
        title={ok ? 'Run exactly the rehearsed run on the robot (the gate opens for it and closes after)' : 'Disabled: every check above must pass'}>Play on robot</button>
    </div>
    {play?.last && <p className={'bz-reason ' + (play.last.ok ? '' : 'warn')}>Last: {play.last.skill}: {play.last.why}</p>}
  </Box>
}
