/* The skill bench: the Library's place to pick a registered skill, run it in the twin, watch it in the console's 3-D
   view and judge it by the numbers, in the empty space and in the space the robot detected (A / B), with the same
   sliders; then, only when every check passes, play that exact run on the robot through the console's own path.
   Left: the skills by group. Middle: the view and its transport. Right: the control panel (Panels.tsx). */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useJson } from '../../../lib/http'
import { send } from '../../../lib/link'
import { useStore } from '../../../lib/store'
import { robotView } from '../../../lib/robot3d'
import { Seg } from '../../../ui/util'
import { BENCH, PLAY_POLL_MS, RUN_POLL_MS, postJson, type Catalog, type Frames, type PlayState, type RunSpec, type RunView, type SkillDetail, type SkillRow } from './api'
import { bench3, Player } from './benchview'
import { boxNames, fmt, freeName, groupSkills, normSpec, pairNames, rateText, sameSpec, shortVersion } from './logic'
import { BoxesBox, CompareBox, OutcomeBox, ParamsBox, PlayBox, SpaceBox, SpeedBox, type Settings, type Space } from './Panels'

const RATES = [1, 2, 5, 10, 20]  // playback rates (a gesture at the robot's caps is slow motion: a 3 s wave takes ~100 s)
const SCENE_DEBOUNCE_MS = 500   // settings that change the scene are previewed this long after the last change
const DEFAULTS: Omit<Settings, 'space' | 'test'> = { look: null, start: null, seed: 0, item: null, cls: 'near', timeScale: null, params: {}, obstacles: [] }

interface Slot { view: RunView; frames: Frames }
const emptyFrames = (): Frames => ({ from: 0, n: 0, time: [], q: [], base: [], b: [] })
const SPACE_NAMES: Record<Space, string> = { empty: 'empty', test: 'test scene', detected: 'detected' }
const spaceName = (k: Space, kind: string | undefined) => k === 'test' && kind === 'action' ? 'test table' : SPACE_NAMES[k]

function specOf(skill: SkillRow, cat: Catalog, s: Settings): RunSpec {
  const g = skill.kind === 'gesture'
  const scene = s.space === 'empty' ? cat.scenes.empty : s.space === 'detected' ? 'detected' : s.test
  return normSpec({ skill: skill.id, scene, look: s.space === 'detected' ? s.look : null, start: g ? s.start : null,
    seed: g ? 0 : s.seed, item: g ? null : s.item, speed_class: g ? s.cls : 'near', time_scale: g ? s.timeScale : null,
    params: s.params, obstacles: s.obstacles })
}

/* ---- the list ---------------------------------------------------------------------------------------------- */
function SkillList({ rows, pick, picked }: { rows: SkillRow[]; pick: (id: string) => void; picked: string | null }) {
  const [q, setQ] = useState('')
  return <aside className="bz-side bz-bench-list" aria-label="Registered skills">
    <input className="bz-search" type="search" placeholder="Filter skills" value={q} onChange={e => setQ(e.target.value)} />
    {groupSkills(rows, q).map(([g, rs]) => <section key={g} className="bz-bench-group">
      <h3>{g}<small>{rs.length}</small></h3>
      {rs.map(r => <button key={r.id} className={'bz-job bz-bench-skill' + (picked === r.id ? ' on' : '')} onClick={() => pick(r.id)}
        disabled={!!r.error} title={r.error || r.why_not || r.summary}>
        <span className="bz-job-top"><b>{r.name}</b><span className={'bz-pill ' + (r.error ? 'bad' : r.real_ok ? 'ok' : 'quiet')}>{r.error ? 'broken' : r.real_ok ? 'real ok' : 'twin only'}</span></span>
        <span className="bz-bench-facts">
          <span title="registry folder">{r.source}</span>
          {r.speed?.class && <span title="the speed class its tape was timed under">{r.speed.class}</span>}
          {r.rates?.length ? <span title={r.rates.map(x => x.scope).join('\n')}>gate {rateText(r.rates)}</span> : <span className="quiet">no gate rate</span>}
          {r.version && <span title={r.version}>v {shortVersion(r.version)}</span>}
          {Object.keys(r.params || {}).length > 0 && <span>{Object.keys(r.params || {}).length} params</span>}
          {r.duration_s != null && <span>{fmt(r.duration_s, 0)} s</span>}
          {r.task && <span>{r.task}</span>}
        </span>
        {!r.runnable && !r.error && <span className="hint">not on the bench: {r.why_not}</span>}
      </button>)}
    </section>)}
  </aside>
}

/* ---- the bench ------------------------------------------------------------------------------------------------- */
export function Bench({ initial }: { initial?: string | null }) {
  const cat = useJson<Catalog>(BENCH.skills)
  const [skillId, setSkillId] = useState<string | null>(initial || null)
  const det = useJson<SkillDetail>(skillId ? BENCH.skill(skillId) : null)
  const skill = det.data && det.data.id === skillId ? det.data : null
  const [s, setS] = useState<Settings | null>(null)
  const set = useCallback((p: Partial<Settings>) => setS(x => x && { ...x, ...p }), [])
  const [slots, setSlots] = useState<Partial<Record<Space, Slot>>>({})
  const [running, setRunning] = useState<{ id: string; space: Space } | null>(null)
  const [queue, setQueue] = useState<Space[]>([])
  const [err, setErr] = useState<string | null>(null)
  const [t, setT] = useState(0), [playing, setPlaying] = useState(false), [rate, setRate] = useState(RATES[2])
  const host = useRef<HTMLDivElement>(null)
  const player = useMemo(() => new Player(), [])
  const model = useStore(x => x.model), lost = useStore(x => x.lost)
  const skillNow = useRef(skillId)
  skillNow.current = skillId

  // the view: the console's one renderer, solo while the bench is open
  useEffect(() => {
    if (!host.current) return
    bench3.open(host.current); player.onTime = (tt, p) => { setT(tt); setPlaying(p) }
    return () => { player.stop(); bench3.close() }
  }, [player])
  useEffect(() => { if (model) robotView.load(model).then(() => { bench3.home(); robotView.markDirty() }) }, [model])

  // a new skill: its defaults (the empty space for a gesture, the demo table for an action)
  useEffect(() => {
    if (!skill || !cat.data) return
    const sc = cat.data.scenes, g = skill.kind === 'gesture'
    setS({ ...DEFAULTS, space: g ? 'empty' : 'test', test: g ? sc.gesture.find(w => w.id !== sc.empty)?.id || sc.empty : sc.action[0]?.id || 'demo',
      look: sc.looks[0]?.stamp || null, cls: skill.speed_info?.robot_class || 'near',
      params: Object.fromEntries(Object.entries(skill.params || {}).map(([k, d]) => [k, d.default])) })
    setSlots({}); player.stop(); setErr(null)
  }, [skill, cat.data, player])

  const spec = useMemo(() => skill && cat.data && s ? specOf(skill, cat.data, s) : null, [skill, cat.data, s])
  const shown = s ? slots[s.space] || null : null
  const shownRun = shown?.view.mode === 'run' ? shown : null
  const stale = !!shownRun && !!spec && !sameSpec(shownRun.view.spec, spec)

  // start a run (or a scene preview) of the current settings in a space
  const start = useCallback(async (space: Space, mode: 'run' | 'scene') => {
    if (!skill || !cat.data || !s) return
    try {
      setErr(null)
      const sp = specOf(skill, cat.data, { ...s, space })
      const { id } = await postJson<{ id: string }>(BENCH.runs, { mode, spec: sp })
      setRunning({ id, space })
    } catch (e) { setErr(String((e as Error).message || e)) }
  }, [skill, cat.data, s])

  // read the running run as it goes: its scene first, its frames as they come
  useEffect(() => {
    if (!running) return
    let n = 0, frames = emptyFrames(), alive = true
    const tick = async () => {
      try {
        const v = await (await fetch(BENCH.run(running.id, n))).json() as RunView
        if (!alive) return
        const f = v.frames
        frames = { ...frames, n: f.n, time: frames.time.concat(f.time), q: frames.q.concat(f.q), base: frames.base.concat(f.base), b: frames.b.concat(f.b) }
        n = frames.time.length
        if (v.spec.skill === skillNow.current) setSlots(x => {  // (a run of a skill picked before: not this one's)
          const prev = x[running.space]
          return { ...x, [running.space]: { view: { ...v, scene: v.scene || (prev?.view.id === v.id ? prev.view.scene : null) }, frames } }
        })
        if (v.state === 'running') setTimeout(tick, RUN_POLL_MS)
        else { setRunning(null); setQueue(q => q.slice(1)) }
      } catch (e) { if (alive) { setErr(String(e)); setRunning(null) } }
    }
    tick()
    return () => { alive = false }
  }, [running])

  // the second run of "both", once the first ended
  useEffect(() => { if (!running && queue.length) start(queue[0], 'run') }, [running, queue, start])

  // preview the scene when what makes it changes and nothing runs
  const sceneKey = spec ? JSON.stringify([spec.skill, spec.scene, spec.look, spec.start, spec.seed, spec.item]) : ''
  useEffect(() => {
    if (!spec || running || (shown && shown.view.spec && JSON.stringify([shown.view.spec.skill, shown.view.spec.scene, shown.view.spec.look,
      shown.view.spec.start, shown.view.spec.seed, shown.view.spec.item]) === sceneKey)) return
    const h = setTimeout(() => start(s!.space, 'scene'), SCENE_DEBOUNCE_MS)
    return () => clearTimeout(h)
  }, [sceneKey])  // eslint-disable-line react-hooks/exhaustive-deps

  // draw what is shown: its scene, the boxes (the settings' own: dragging moves them now), the frames
  const hot = useMemo(() => {
    const r = shownRun?.view.result
    return [...pairNames(r?.cause?.pair), ...pairNames(r?.cause?.hit), ...(r?.contacts || []).flatMap(pairNames), ...(r?.clearance?.worst || []).flatMap(w => pairNames(w.pair))]
  }, [shownRun])
  useEffect(() => { bench3.setScene(shown?.view.scene || null, hot) }, [shown?.view.scene, hot])
  useEffect(() => { bench3.setBoxes(s?.obstacles || [], boxNames(hot)) }, [s?.obstacles, hot])
  useEffect(() => { player.load(shownRun ? shownRun.frames : null); if (!shownRun) player.pause() }, [shownRun, player])
  useEffect(() => { player.rate = rate }, [rate, player])
  useEffect(() => {
    bench3.onDrag = (name, x, y, done) => { if (done) setS(v => v && { ...v, obstacles: v.obstacles.map(o => o.name === name ? { ...o, x: +x.toFixed(3), y: +y.toFixed(3) } : o) }) }
    return () => { bench3.onDrag = null }
  }, [])

  // Play on robot: the server's checks for the shown run, while it passes
  const passing = shownRun?.view.state === 'done' && shownRun.view.result?.verdict === 'pass'
  const play = useJson<PlayState>(passing ? BENCH.play(shownRun!.view.id) : null, PLAY_POLL_MS)

  const rows = cat.data?.skills || []
  const end = player.end, phases = shownRun?.view.result?.times
  const items = shown?.view.scene?.start?.task_items as string[] | undefined
  return <div className="bz-body bz-bench">
    <SkillList rows={rows} pick={id => setSkillId(id)} picked={skillId} />
    <div className="bz-bench-mid">
      <header className="bz-bench-head">
        {skill ? <><h2>{skill.name}<small>{skill.id} · {skill.group}</small></h2><span className="hint">{skill.summary}</span></>
          : <h2>{cat.err ? <span className="bz-reason bad">{cat.err}</span> : cat.data ? 'Pick a skill' : 'Loading the registries…'}</h2>}
      </header>
      <div className="bz-bench-view" ref={host} onDoubleClick={() => bench3.home()}>
        {!robotView.model && <div className="wmsg">{model ? 'Loading the robot model…' : 'Waiting for the console…'}</div>}
        {s && <div className="bz-bench-ab" onPointerDown={e => e.stopPropagation()}>
          <span className="hint">showing</span>
          <Seg value={s.space} options={(skill?.kind === 'gesture' ? ['empty', 'test', 'detected'] : ['test', 'detected']).map(k =>
            [k as Space, spaceName(k as Space, skill?.kind) + (slots[k as Space]?.view.mode === 'run' ? ` · ${slots[k as Space]!.view.result?.verdict ?? '…'}` : ''), ''] as [Space, string, string])}
            onChange={v => set({ space: v })} />
        </div>}
      </div>
      <div className="bz-bench-transport">
        <button className="ghost" disabled={!shownRun} onClick={() => playing ? player.pause() : player.play()}>{playing ? 'Pause' : 'Play'}</button>
        <button className="ghost" disabled={!shownRun} onClick={() => { player.seek(0); player.play() }} title="From the start">Replay</button>
        <div className="bz-bench-scrub">
          <input type="range" min={0} max={end || 1} step={0.05} value={t} disabled={!shownRun} onChange={e => { player.pause(); player.seek(+e.target.value) }} aria-label="Time" />
          {phases && end > 0 && <div className="bz-bench-marks">{[phases.lead_in_s, (phases.lead_in_s || 0) + (phases.clip_s || 0)].map((x, i) =>
            x ? <i key={i} style={{ left: `${(x / end) * 100}%` }} title={i ? 'the way out starts' : 'the gesture starts'} /> : null)}</div>}
        </div>
        <span className="num bz-bench-time">{fmt(t, 1)} / {fmt(end, 1)} s</span>
        <Seg value={String(rate)} options={RATES.map(r => [String(r), `${r}×`, `${r} times real time`] as [string, string, string])} onChange={v => setRate(+v)} />
      </div>
    </div>
    <aside className="bz-detail bz-bench-panel" aria-label="Controls">
      {!skill || !s || !cat.data ? <p className="hint">{det.err || (skillId ? 'Loading the skill…' : 'Pick a skill on the left.')}</p> : <>
        <div className="bz-bench-actions">
          <button className="bz-bench-go" disabled={!!running || !skill.runnable} onClick={() => start(s.space, 'run')}>Rehearse in twin</button>
          {skill.kind === 'gesture'
            ? <button className="ghost" disabled={!!running || !s.look} onClick={() => setQueue(['empty', 'detected'])} title="The empty space, then the detected one: A / B">Both: empty + detected</button>
            : <button className="ghost" disabled={!!running || !s.look} onClick={() => setQueue(['test', 'detected'])} title="The test table, then the detected space">Both: test + detected</button>}
          {running && <button className="ghost" onClick={() => { postJson(BENCH.stop(running.id), {}).catch(() => null); setQueue([]) }}>Stop</button>}
        </div>
        {err && <p className="bz-reason bad">{err}</p>}
        <OutcomeBox run={shown?.view || null} stale={stale} />
        <CompareBox runs={(skill.kind === 'gesture' ? ['empty', 'test', 'detected'] : ['test', 'detected']).map(k => [spaceName(k as Space, skill.kind), slots[k as Space]?.view || null])} />
        <SpaceBox skill={skill} scenes={cat.data.scenes} s={s} set={set} items={items || []} />
        <SpeedBox skill={skill} s={s} set={set} />
        <ParamsBox skill={skill} s={s} set={set} />
        <BoxesBox s={s} set={set} fresh={stem => freeName(s.obstacles, stem)} />
        <PlayBox play={play.data} same={!stale && !!shownRun} lost={lost}
          onPlay={() => shownRun && spec && send({ cmd: 'skill_play', run: shownRun.view.id, spec })} />
      </>}
    </aside>
  </div>
}
