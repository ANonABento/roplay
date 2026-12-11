/* The skill viewer's right-hand panel and the obstacles over the 3-D view, one box per concern, the same shape each
   (a heading, the controls, the numbers): what happened (one line, the numbers folded), the space, the speed (one
   slider in rad/s), the skill's own parameters, Play on robot, and the skill's details (versions, gate, guards). */
import { useState } from 'react'
import { Seg } from '../../../ui/util'
import { prefs } from '../../../lib/store'
import type { Check, Entry, Obstacle, ParamDecl, PlayState, Result, Scenes, SkillDetail, SpeedScale, Version } from './api'
import { LIMIT_WORDS, SPACES, clamp, fmt, latestLook, limitedBy, onRobot, outcomeLine, pairWords, rateText, shortVersion, type Settings, type Start, type Tone } from './logic'

export function Box({ title, note, children, tone }: { title: string; note?: React.ReactNode; children: React.ReactNode; tone?: string }) {
  return <section className={'bz-block bz-bench-box' + (tone ? ' ' + tone : '')}>
    <h4>{title}{note && <small>{note}</small>}</h4>
    {children}
  </section>
}
export function Row({ k, children, title }: { k: string; children: React.ReactNode; title?: string }) {
  return <div className="bz-bench-row" title={title}><span className="bz-bench-k">{k}</span><span className="bz-bench-v">{children}</span></div>
}
type Set = (p: Partial<Settings>) => void

/* ---- what is shown and what happened ------------------------------------------------------------------------ */
/** What the view shows now: the saved tape, a twin run (running or done), or why there is nothing. */
export type Shown =
  | { kind: 'tape'; rates: string; duration_s: number }
  | { kind: 'running'; doing: string; sim_s: number | null | undefined }
  | { kind: 'run'; result: Result }
  | { kind: 'error'; why: string }
  | { kind: 'none'; why: string }

export function OutcomeBox({ shown, onTwin }: { shown: Shown; onTwin?: () => void }) {
  if (shown.kind === 'tape') return <Box title="WHAT HAPPENED" tone="ok" note="saved tape">
    <p className="bz-reason">Plays the saved tape{shown.rates ? `: the gate passed it ${shown.rates} in the twin` : ''}.</p>
    {onTwin && <p className="hint">Its numbers (fit, clearance, the guard) come from a twin run: <button className="bz-link" onClick={onTwin}>run it in the twin</button></p>}
  </Box>
  if (shown.kind === 'running') return <Box title="WHAT HAPPENED" tone="run" note="running in the twin…">
    <p className="hint">{shown.doing || 'starting'}{shown.sim_s != null ? ` · twin at ${fmt(shown.sim_s, 1)} s` : ''}</p></Box>
  if (shown.kind === 'error') return <Box title="WHAT HAPPENED" tone="bad"><p className="bz-reason bad">{shown.why}</p></Box>
  if (shown.kind === 'none') return <Box title="WHAT HAPPENED"><p className="hint">{shown.why}</p></Box>
  const r = shown.result, [tone, line] = outcomeLine(r)
  return <Box title="WHAT HAPPENED" tone={tone} note={`twin · ${fmt(r.wall_s, 1)} s`}>
    <p className={'bz-reason bz-bench-line ' + tone} title={line}>{line}</p>
    <details className="bz-files"><summary>the numbers</summary>
      <p className="bz-reason">{r.say}</p>
      {r.kind === 'gesture' ? <GestureNumbers r={r} /> : <ActionNumbers r={r} />}
    </details>
  </Box>
}
export const toneOf = (s: Shown): Tone | 'run' | 'quiet' => s.kind === 'run' ? outcomeLine(s.result)[0] : s.kind === 'running' ? 'run'
  : s.kind === 'error' ? 'bad' : s.kind === 'tape' ? 'ok' : 'quiet'

function GestureNumbers({ r }: { r: Result }) {
  const t = r.times || {}, c = r.clearance, g = r.guard
  return <div className="bz-bench-rows">
    <Row k="size">{r.scale == null ? 'refused' : `${fmt(r.scale * 100, 0)} %`} <span className="hint">(smallest allowed {fmt((r.min_scale || 0) * 100, 0)} %)</span></Row>
    {r.cause?.pair && <Row k="in the way">{pairWords(r.cause.pair)}: {fmt(r.cause.dist_mm, 1)} mm (needs {fmt(r.cause.need_mm, 1)}) on {r.cause.at}</Row>}
    <Row k="contacts">{r.contacts?.length ? r.contacts.map(pairWords).join(', ') : 'none'} · too close {r.clearance_violations ?? 0}×</Row>
    {c && <Row k="closest">{c.min_gap_mm == null ? 'nothing near' : `${fmt(c.min_gap_mm, 1)} mm`} <span className="hint">(kept: {c.gap_mm} mm to things, {c.self_gap_mm} mm to itself)</span></Row>}
    {g && <Row k="top speed">{fmt(g.top_speed_rad_s, 3)} of {fmt(g.cap_rad_s, 2)} rad/s <span className="hint">({g.ticks} ticks{g.refused ? ' · refused: ' + g.refused : ''})</span></Row>}
    <Row k="limited by">{LIMIT_WORDS[(r.timing.binds || 'none') as keyof typeof LIMIT_WORDS] || r.timing.binds}</Row>
    <Row k="times">in {fmt(t.lead_in_s, 1)} s · gesture {fmt(t.clip_s, 1)} s · out {fmt(t.lead_out_s, 1)} s · all {fmt(t.played_s, 1)} s</Row>
    {(r.notes || []).map(n => <Row key={n} k="note">{n}</Row>)}
    {r.fit && r.fit.length > 1 && <Row k="sizes tried">{r.fit.map(f => `${fmt(f.scale * 100, 0)} %${f.ok ? '' : ' ✗'}`).join(' · ')}</Row>}
  </div>
}
function ActionNumbers({ r }: { r: Result }) {
  const st = r.stand?.step
  return <div className="bz-bench-rows">
    <Row k="outcome">{r.outcome}{r.why_not ? ` · ${r.why_not}` : ''}</Row>
    <Row k="item">{r.item} ({r.task})</Row>
    {r.rehearsal && <Row k="planner">{r.rehearsal.ok ? 'rehearsal passed' : 'rehearsal refused'}{r.rehearsal.grip ? ` · grip ${r.rehearsal.grip}` : ''} · {r.tries ?? 0} grips tried{r.rehearsal.wall_s != null ? ` · ${fmt(r.rehearsal.wall_s, 0)} s` : ''}</Row>}
    {r.cause && <Row k="cause">{r.cause.bound}{r.cause.hit ? ` · ${pairWords(r.cause.hit)}` : ''}{r.cause.label ? ` · ${r.cause.label}` : ''}</Row>}
    {r.stand && <Row k="stance">{st ? `step ${fmt(st.dx * 100, 0)} cm ahead, ${fmt(st.dy * 100, 0)} cm left, ${fmt(st.dyaw, 0)}°: the rehearsal passes there` : r.stand.why || 'none found'}</Row>}
    {r.judge && <Row k="state check">{r.judge.ok ? 'passed' : String(r.judge.why || 'failed')}</Row>}
    {r.guard && <Row k="top speed">{fmt(r.guard.top_speed_rad_s, 3)} of {fmt(r.guard.cap_rad_s, 2)} rad/s ({r.guard.ticks} ticks)</Row>}
    <Row k="times">played {fmt(r.times?.played_s, 1)} s · twin {fmt(r.sim_s, 1)} s</Row>
  </div>
}

/* ---- space ------------------------------------------------------------------------------------------------ */
const STARTS: [Start, string, string][] = [['made', 'As made', 'The pose the gesture was made from'],
  ['robot', 'Where the robot is', 'The robot\'s joints now (the live feed): the run Play on robot needs']]
export function SpaceBox({ kind, scenes, s, set, live }: { kind: 'gesture' | 'action'; scenes: Scenes; s: Settings; set: Set
  live?: Record<string, number> | null }) {
  const look = latestLook(scenes)
  const fromRobot = kind === 'gesture' && s.start === 'robot'
  return <Box title="SPACE">
    <Seg value={s.space} options={SPACES[kind]} onChange={v => set({ space: v })} />
    {s.space === 'around' && (look
      ? <p className="hint">The robot's latest look ({lookTime(look.stamp)}): {count(look.items?.length ?? 0, 'item')}, {count(look.obstacles ?? 0, 'obstacle')}{look.joints ? ', from where it stood' : ''}.</p>
      : <p className="bz-reason warn">No look yet in this console's data folder: take one on the robot.</p>)}
    {kind === 'gesture' && <>
      <Seg value={s.start || 'made'} options={STARTS} onChange={v => set(v === 'robot' ? { start: v, joints: live || null } : { start: v, joints: null })} />
      {fromRobot && (s.joints
        ? <p className="hint">From the robot's joints as they were when taken. <button className="bz-link" disabled={!live}
            onClick={() => set({ joints: live || null })} title="The robot moved: rehearse from where it is now">take again</button></p>
        : <p className="bz-reason warn">No live joints from the robot yet (the joint feed): {live ? <button className="bz-link" onClick={() => set({ joints: live })}>take them</button> : 'waiting for it'}.</p>)}
    </>}
  </Box>
}
const count = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`
const lookTime = (stamp: string) => stamp.replace(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/, '$2-$3 $4:$5')

/* ---- speed: one slider in rad/s ---------------------------------------------------------------------------- */
const SPEED_STEP = 0.05  // rad/s per slider step
export function SpeedBox({ skill, scale, s, set }: { skill: SkillDetail; scale: SpeedScale; s: Settings; set: Set }) {
  const info = skill.speed_info
  if (skill.kind !== 'gesture' || !info || s.speed == null) return <Box title="SPEED">
    <p className="hint">The planner times this action itself, at the robot's cap ({fmt(scale.robot, 2)} rad/s).</p></Box>
  const v = s.speed, safe = onRobot(scale, v), lim = limitedBy(info, scale, v)
  const at = (x: number) => `${((x - scale.min) / (scale.max - scale.min)) * 100}%`
  const saved = info.saved_speed_rad_s
  return <Box title="SPEED" note={`${fmt(v, 2)} rad/s`} tone={safe ? undefined : 'warn'}>
    <div className="bz-bench-speed">
      <input type="range" min={scale.min} max={scale.max} step={SPEED_STEP} value={clamp(v, scale.min, scale.max)}
        onChange={e => set({ speed: +e.target.value })} aria-label="Joint speed, rad/s" />
      <i className="bz-bench-cap" style={{ left: at(scale.robot) }} title={`${scale.robot} rad/s: safe on the robot today`} />
      {saved != null && <i className="bz-bench-saved" style={{ left: at(saved) }} title={`${saved} rad/s: the speed its tape was saved at`} />}
    </div>
    <div className="bz-bench-scale hint"><span>{fmt(scale.min, 1)}</span><span>{fmt(scale.max, 1)} rad/s (the code's ceiling)</span></div>
    <p className={'bz-reason ' + (safe ? '' : 'warn')}>{safe ? `Safe on the robot today (at most ${fmt(scale.robot, 2)} rad/s).` : 'Twin only until measured on the robot.'}</p>
    <p className="hint" title="The view previews this speed at once; a twin run at it says what the robot may play">
      Limited by: {LIMIT_WORDS[lim.binds]} · the gesture about {fmt(lim.duration_s, 0)} s, plus its ways in and out
      {saved != null && Math.abs(saved - v) > 1e-6 && <> · <button className="bz-link" onClick={() => set({ speed: saved })}>back to the saved {fmt(saved, 2)}</button></>}</p>
  </Box>
}

/* ---- the skill's own parameters (its declared `params`) ------------------------------------------------------- */
export function ParamsBox({ skill, s, set }: { skill: SkillDetail; s: Settings; set: Set }) {
  const decl = Object.entries(skill.params || {})
  if (!decl.length && !(skill.param_problems || []).length) return null
  return <Box title="PARAMETERS">
    {decl.map(([k, d]) => <ParamRow key={k} name={k} d={d} v={s.params[k] ?? d.default} set={v => set({ params: { ...s.params, [k]: v } })} />)}
    {(skill.param_problems || []).map(p => <p key={p} className="bz-reason warn">{p}</p>)}
  </Box>
}
const UNIT_INLINE_MAX = 12  // a longer unit ("0 = r_arm (as filmed), 1 = l_arm") goes under the slider
function ParamRow({ name, d, v, set }: { name: string; d: ParamDecl; v: number; set: (v: number) => void }) {
  const step = d.step || (d.max - d.min) / 100, short = d.unit.length <= UNIT_INLINE_MAX
  return <Row k={name} title={d.doc}>
    <input type="range" min={d.min} max={d.max} step={step} value={v} onChange={e => set(+e.target.value)} />
    <span className="num bz-bench-pv">{+v.toFixed(3)}{short && d.unit ? ' ' + d.unit : ''}</span>
    {Math.abs(v - d.default) > 1e-9 && <button className="bz-link" onClick={() => set(d.default)} title={`back to the default (${d.default})`}>↺</button>}
    {!short && <span className="hint bz-bench-unit">{d.unit}</span>}
  </Row>
}

/* ---- Play on robot -------------------------------------------------------------------------------------------- */
const SPEED_WORDS: Record<string, string> = { near: 'near (people may be near)', operator: 'operator (only you, at the e-stop)' }
export function PlayBox({ play, why, lost, onPlay, onClear, canClear, live }: { play: PlayState | null; why: string | null; lost: boolean
  onPlay: () => void; onClear?: (who: string, ok: boolean) => void; canClear?: string | null; live?: string | null }) {
  const [sure, setSure] = useState(false)
  const checks: Check[] = [{ name: 'this page', ok: !why && !lost, why: lost ? 'the safety link is lost' : why || '' },
    ...(play?.checks || [{ name: 'rehearsed', ok: false, why: 'no finished twin run of these settings' }])]
  const bad = checks.find(c => !c.ok), ok = !bad
  const sp = play?.speed, last = play?.last
  return <Box title="PLAY ON ROBOT" tone={ok ? 'warn' : undefined} note={sp ? `${sp.mode} speed` : undefined}>
    {sp && <p className={'hint' + (sp.mode === 'operator' ? ' warn' : '')} title="The console's speed setting (Setup): what the robot runs at">
      Robot speed now: {SPEED_WORDS[sp.mode] || sp.mode}, joints up to {fmt(sp.cap_rad_s, 2)} rad/s, arm points under {fmt(sp.link_m_s, 2)} m/s
      {play?.rehearsed != null ? ` · rehearsed at ${fmt(play.rehearsed, 2)} rad/s` : ''}</p>}
    {live && <p className="bz-reason warn">{live}</p>}
    <p className={'hint' + (ok ? '' : ' bz-bench-why')}>{ok ? 'Every check passes.' : `Not now: ${bad!.why}`}</p>
    <details className="bz-files"><summary>{checks.filter(c => c.ok).length} of {checks.length} checks pass</summary>
      <ul className="bz-bench-checks">{checks.map(c => <li key={c.name} className={c.ok ? 'ok' : 'bad'}><b>{c.ok ? '✓' : '✗'}</b> {c.name}{!c.ok && c.why && <span className="hint"> · {c.why}</span>}</li>)}</ul>
    </details>
    <div className="bz-bench-tools">
      <label className="hint"><input type="checkbox" checked={sure} disabled={!ok} onChange={e => setSure(e.target.checked)} /> the space is clear and I am at the stop</label>
      <button className="bz-bench-play" disabled={!ok || !sure} onClick={() => { setSure(false); onPlay() }}
        title={ok ? 'Run exactly the twin run shown on the robot (the gate opens for it and closes after)' : 'Disabled: every check must pass'}>Play on robot</button>
    </div>
    {last && <div className={'bz-reason ' + (last.ok ? '' : 'warn')}>Last: {last.skill}: {last.why}
      {(last.tracking?.arm || last.tracking?.head) && <span className="hint"> · tracking{last.tracking.arm ? ` arm ${fmt(last.tracking.arm.max_mrad, 0)} mrad (${last.tracking.arm.worst_joint})` : ''}
        {last.tracking.head ? ` head ${fmt(last.tracking.head.path_max_mrad, 0)} mrad off its path` : ''}</span>}
      {last.speed_mode && <span className="hint"> · at {last.speed_mode} speed</span>}
      {last.record && <span className="hint mono" title="The playback record on the robot: commanded vs measured joints"> · {last.record.split('/').pop()}</span>}</div>}
    {onClear && <ClearBox play={play} onClear={onClear} canClear={canClear || null} />}
  </Box>
}

/** Clearing a gesture for the robot (its manifest's real_ok), after watching its twin run: who, logged with the time
 *  and the speed of the run watched (console/bench.py skill_clear). */
function ClearBox({ play, onClear, canClear }: { play: PlayState | null; onClear: (who: string, ok: boolean) => void; canClear: string | null }) {
  const [who, setWho] = useState<string>(() => prefs.get('bench_who', ''))
  const cl = play?.clearance, cleared = !!play?.real_ok
  const name = who.trim()
  return <div className="bz-bench-clear">
    <p className="hint">{cleared
      ? cl?.ok ? `Cleared for the robot by ${cl.who} (${cl.when}) up to ${fmt(cl.speed_rad_s, 2)} rad/s.` : 'Cleared for the robot (in its manifest).'
      : 'Not cleared for the robot yet: watch its twin run, then clear it.'}</p>
    <div className="bz-bench-tools">
      <input className="bz-search" value={who} placeholder="your name" aria-label="Who clears it" maxLength={40}
        onChange={e => { setWho(e.target.value); prefs.set('bench_who', e.target.value) }} />
      {!cleared ? <button disabled={!name || !!canClear} title={canClear || 'Set real_ok for this gesture: logged with your name, the time and this run\'s speed'}
        onClick={() => onClear(name, true)}>Clear for the robot</button>
        : <button className="ghost" disabled={!name} onClick={() => onClear(name, false)} title="Take the clearance back (logged)">Take back</button>}
    </div>
    {!cleared && canClear && <p className="hint">{canClear}</p>}
  </div>
}

/* ---- the skill itself: versions, gate, guards, where it is ------------------------------------------------------ */
export function AboutBox({ entry, version, pickVersion, open }: { entry: Entry; version: string | null; pickVersion: (id: string) => void; open: (id: string) => void }) {
  const v: Version | undefined = entry.versions.find(x => x.id === version) || entry.versions[0]
  return <Box title="ABOUT">
    {entry.tool && <Row k="the brain">{entry.brain ? <>calls it as <code>{entry.tool}</code></> : 'not offered'}</Row>}
    {entry.args?.length ? <Row k="arguments">{entry.args.join(', ')}</Row> : null}
    {entry.implements && <Row k="does"><button className="bz-link" onClick={() => open(entry.implements!)}>{entry.implements}</button> (the action it implements)</Row>}
    {entry.implemented_by.length > 0 && <Row k="runs in twin">{entry.implemented_by.map(id => <button key={id} className="bz-link" onClick={() => open(id)}>{id}</button>)}
      <span className="hint">(its planned version)</span></Row>}
    {entry.versions.length > 1 && <Row k="version">
      <select value={v?.id} onChange={e => pickVersion(e.target.value)} aria-label="Version">{entry.versions.map((x, i) =>
        <option key={x.id} value={x.id}>{versionLabel(x)}{i === 0 ? ' (newest)' : ''}</option>)}</select></Row>}
    {v && <>
      <Row k="gate">{rateText(v.rates) ? `${rateText(v.rates)} in the twin` : 'no rate'} · {v.real_ok ? 'cleared for the robot' : 'twin only'}</Row>
      {v.saved_speed_rad_s != null && <Row k="saved at">{fmt(v.saved_speed_rad_s, 2)} rad/s{v.duration_s != null ? ` · ${fmt(v.duration_s, 0)} s` : ''}</Row>}
      <Row k="from"><span className="mono">{v.source}</span> · {v.made || '—'} · v {shortVersion(v.version)}</Row>
    </>}
    {entry.guards.length > 0 && <Row k="guards">{entry.guards.join(', ')}</Row>}
    {entry.safety_mode && <Row k="safety">{entry.safety_mode === 'rehearse' ? 'rehearsed in the twin first' : entry.safety_mode === 'monitor' ? 'watched while it runs' : entry.safety_mode}</Row>}
  </Box>
}
const versionLabel = (v: Version) => `${v.source}${v.saved_speed_rad_s != null ? ` · ${v.saved_speed_rad_s} rad/s` : v.speed_class ? ` · ${v.speed_class}` : ''}${v.made ? ` · ${v.made.slice(5)}` : ''}`

/* ---- the person's boxes, over the 3-D view ------------------------------------------------------------------ */
const PRESETS: Record<string, Omit<Obstacle, 'name'>> = {
  box: { x: 0.5, y: -0.35, z: 0.9, size: [0.15, 0.15, 0.15] },          // a box about at the hands' height, right of centre
  pillar: { x: 0.35, y: -0.6, z: 0.8, size: [0.15, 0.15, 1.6] },        // floor to above the head, beside the right arm
}
const FIELD_STEP_M = 0.01, MIN_SIDE_M = 0.01
export function Obstacles({ s, set, picked, pick, fresh }: { s: Settings; set: Set; picked: string | null; pick: (n: string | null) => void; fresh: (stem: string) => string }) {
  const put = (name: string, p: Partial<Obstacle>) => set({ obstacles: s.obstacles.map(o => o.name === name ? { ...o, ...p } : o) })
  const o = s.obstacles.find(x => x.name === picked)
  return <div className="bz-bench-obs" onPointerDown={e => e.stopPropagation()}>
    <div className="bz-bench-tools">{Object.keys(PRESETS).map(k =>
      <button key={k} className="ghost" onClick={() => { const name = fresh(k); set({ obstacles: [...s.obstacles, { name, ...PRESETS[k] }] }); pick(name) }}>+ {k}</button>)}
      {!s.obstacles.length && <span className="hint">drag a box in the view</span>}</div>
    {s.obstacles.map(x => <div key={x.name} className={'bz-bench-ob' + (x.name === picked ? ' on' : '')}>
      <button className="bz-link" onClick={() => pick(x.name === picked ? null : x.name)}>{x.name}</button>
      <button className="bz-link" onClick={() => { set({ obstacles: s.obstacles.filter(y => y.name !== x.name) }); if (x.name === picked) pick(null) }} title="Remove">×</button>
    </div>)}
    {o && <div className="bz-bench-fields">
      {(['x', 'y', 'z'] as const).map(a => <label key={a}><span>{a}</span><input className="bz-bench-num" type="number" step={FIELD_STEP_M} value={+o[a].toFixed(3)} onChange={e => put(o.name, { [a]: +e.target.value })} /></label>)}
      {o.size.map((v, i) => <label key={i}><span>{'xyz'[i]} size</span><input className="bz-bench-num" type="number" min={MIN_SIDE_M} step={FIELD_STEP_M} value={v}
        onChange={e => put(o.name, { size: o.size.map((w, j) => j === i ? Math.max(MIN_SIDE_M, +e.target.value) : w) as [number, number, number] })} /></label>)}
      <span className="hint">m, the robot's floor frame</span>
    </div>}
  </div>
}
