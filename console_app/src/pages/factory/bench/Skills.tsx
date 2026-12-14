/* Library -> Skills (Skills v2, plan M6): every skill once (left, with its status matrix row: the robot's newest
   rehearsal, its last play), shown in the console's 3-D view (middle), its status for the robot now, its settings and
   what happened (right). The settings start as WHAT THE ROBOT USES NOW (logic.ts robotDefaults: its speed setting, from
   where it stands, its latest look); changing one (under Advanced) marks it "custom: not what the session uses".
   Picking a skill plays it at once, in real time: a gesture's saved tape when the settings are the saved ones
   (the empty space, the speed it was saved at, its default parameters, no box), else a twin run, started by itself a
   moment after the last change (the space, the speed, a parameter, a box) and kept by its settings, so going back is
   instant. Until a twin run of exactly these settings has finished, a gesture's view is a PREVIEW that follows the
   speed slider live: the last rehearsal of these settings at another speed (else the saved tape) on the clock the
   chosen speed gives it (logic.ts limitedBy, retimeFrames), labelled as not rehearsed. The latest twin run is the
   rehearsal Play on robot asks for. A skill the bench cannot run says so. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { feed } from '../../../lib/feed'
import { useJson } from '../../../lib/http'
import { send } from '../../../lib/link'
import { goTo, useStore } from '../../../lib/store'
import { contactView } from '../../../lib/settings'
import { setsOf } from '../../../lib/skills'
import { pickedPersona, short, usePicks } from '../../../lib/picks'
import { robotView } from '../../../lib/robot3d'
import { useWant } from '../../../ui/util'
import { BENCH, PLAY_POLL_MS, RUN_POLL_MS, STATUS_POLL_MS, postJson, type Catalog, type Entry, type Frames, type PlayState, type RunView, type SceneMsg, type SkillDetail, type Tape } from './api'
import { bench3, Player } from './benchview'
import { CHIPS, boxNames, chipCount, chipOf, customOf, filterEntries, fmt, freeName, isSavedTape, limitedBy, liveJoints, pairNames, playCell, rateText, retimeFrames, robotCell, robotDefaults, sameButSpeed, specKey, specOf, type BenchStatus, type Cell, type Chip, type Settings } from './logic'
import { AboutBox, Obstacles, OutcomeBox, ParamsBox, PlayBox, SpaceBox, SpeedBox, StatusBox, toneOf, type Shown, type StatusLine } from './Panels'

const SETTLE_MS = 600             // a twin run starts this long after the last change of a setting
const TAPE_BASE = [0, 0, 0, 1, 0, 0, 0]  // a saved tape has no twin: no scene bodies to place (x y z qw qx qy qz)
const KIND_WORDS: Record<string, string> = { gesture: 'gesture', planned: 'planned action', learned: 'learned action', other: 'brain tool' }
const JOINTS_HZ = 2, LIVE_HZ = 30  // the joint feed: enough to take the robot's pose as a start; the robot playing, live
const PLAYING = ['starting', 'moving', 'paused']  // a robot play's progress states while it runs (gesture_player.Progress)
const PROGRESS_STALE_S = 3  // a progress line older than this is not a play running (the player went away)

interface Slot { view: RunView; frames: Frames }
/** What the view plays: a saved tape or a twin run (live: its frames are still coming), of one skill, or a preview of
 *  either at another speed. `factor`: how many times slower than the saved tape its frames are timed (run.py retimed);
 *  `times`: where its way in, its gesture and its way out are, s. */
interface Showing { skill: string | null; id: string; scene: SceneMsg | null; frames: Pick<Frames, 'time' | 'q' | 'b'>; live: boolean
  factor: number; times: Record<string, number | null> | null; preview: boolean }
const emptyFrames = (): Frames => ({ from: 0, n: 0, time: [], q: [], base: [], b: [] })
/** A twin run as the view shows it (its frames on the clock it was run at). */
const showRun = (skill: string | null, x: Slot): Showing => ({ skill, id: x.view.id, scene: x.view.scene, frames: x.frames,
  live: x.view.state === 'running', factor: x.view.result?.timing.factor ?? 1, times: x.view.result?.times || null, preview: false })
const tapeScene = (t: Tape): SceneMsg => ({ bodies: [], names: t.names, q0: t.q0, base: TAPE_BASE, items: [], start: { pose: 'tape' } })

/* ---- the list ---------------------------------------------------------------------------------------------- */
/** One skill's row of the status matrix: the robot (newest rehearsal), its last play. */
export interface MatrixRow { robot: Cell; play: Cell }
function EntryRow({ e, on, pick, m }: { e: Entry; on: boolean; pick: () => void; m?: MatrixRow }) {
  const v = e.versions[0], chip = chipOf(e)
  return <button className={'bz-job bz-bench-skill' + (on ? ' on' : '')} onClick={pick} title={e.error || e.summary} aria-pressed={on} data-skill={e.name}>
    <span className="bz-job-top"><b>{e.name}</b>{e.brain && <span className="bz-pill ok" title={`The brain can call it (${e.tool})`}>brain</span>}</span>
    <span className="bz-job-req">{e.summary}</span>
    {m && e.twin && <span className="bz-bench-status" data-matrix={e.name}>
      <span className={m.robot.level} title={'Robot: ' + m.robot.title}>robot {m.robot.text}</span>
      {m.play.level !== 'none' && <span className={m.play.level} title={'Last play: ' + m.play.title}>· {m.play.text}</span>}</span>}
    <span className="bz-bench-facts">
      <span className={'bz-k-' + chip}>{KIND_WORDS[chip]}</span>
      {e.error ? <span className="bad">does not load</span> : e.twin ? null : <span className="quiet">no twin run</span>}
      {v?.saved_speed_rad_s != null && <span title="the speed its tape was saved at">{v.saved_speed_rad_s} rad/s</span>}
      {rateText(v?.rates) && <span title="the gate's rates in the twin">gate {rateText(v?.rates)}</span>}
      {e.versions.length > 1 && <span title={e.versions.map(x => x.source).join('\n')}>{e.versions.length} versions</span>}
    </span>
  </button>
}

function SkillList({ entries, picked, pick, matrix }: { entries: Entry[]; picked: string | null; pick: (id: string) => void; matrix: (e: Entry) => MatrixRow | undefined }) {
  const [chip, setChip] = useState<Chip>('all'), [q, setQ] = useState('')
  const shown = filterEntries(entries, chip, q)
  return <aside className="bz-side bz-bench-list" aria-label="Skills">
    <div className="bz-chips" role="tablist">{CHIPS.filter(([c]) => chipCount(entries, c)).map(([c, label, title]) =>
      <button key={c} role="tab" aria-selected={chip === c} className={'bz-chip' + (chip === c ? ' on' : '')} title={title} onClick={() => setChip(c)}>
        {label}<small>{chipCount(entries, c)}</small></button>)}</div>
    <input className="bz-search" type="search" placeholder="Filter" value={q} onChange={e => setQ(e.target.value)} aria-label="Filter the skills" />
    {shown.map(e => <EntryRow key={e.id} e={e} on={picked === e.id} pick={() => pick(e.id)} m={matrix(e)} />)}
    {!shown.length && <p className="hint bz-empty">No skill matches.</p>}
  </aside>
}

/* ---- the viewer ------------------------------------------------------------------------------------------------- */
export function Skills({ initial }: { initial?: string | null }) {
  const cat = useJson<Catalog>(BENCH.skills)
  const entries = cat.data?.entries || []
  const [entryId, setEntryId] = useState<string | null>(initial || null)
  const entry = entries.find(e => e.id === entryId) || null
  useEffect(() => { if (!entryId && entries.length) setEntryId(entries[0].id) }, [entryId, entries])
  const [version, setVersion] = useState<string | null>(null)
  useEffect(() => setVersion(null), [entryId])
  const skillId = entry?.twin ? version || entry.skill : null
  const det = useJson<SkillDetail>(skillId ? BENCH.skill(skillId) : null)
  const skill = det.data && det.data.id === skillId ? det.data : null

  const [s, setS] = useState<Settings | null>(null)
  const set = useCallback((p: Partial<Settings>) => setS(x => x && { ...x, ...p }), [])
  const [box, pickBox] = useState<string | null>(null)
  const [runs, setRuns] = useState<Record<string, Slot>>({})
  const [polling, setPolling] = useState<{ id: string; key: string } | null>(null)
  const [twinFor, setTwinFor] = useState<Set<string>>(new Set())  // settings whose saved tape the person asked to run in the twin
  const [err, setErr] = useState<string | null>(null)
  const [t, setT] = useState(0), [playing, setPlaying] = useState(false)
  const host = useRef<HTMLDivElement>(null)
  const player = useMemo(() => new Player(), [])
  const model = useStore(x => x.model), lost = useStore(x => x.lost)
  // a gesture playing on the robot: the view shows the real arm (the live joint feed) and the twin's plan as a ghost
  const prog = useStore(x => x.skillProgress), homing = useStore(x => x.session.homing)
  const playingNow = !!(prog && PLAYING.includes(prog.state) && Date.now() / 1000 - prog.at < PROGRESS_STALE_S) || /^playing /.test(homing || '')
  useWant(() => ({ hz: playingNow ? LIVE_HZ : JOINTS_HZ }), [playingNow])
  const live = liveJoints(feed.names, feed.q)
  const liveRef = useRef(live)
  liveRef.current = live
  const status = useJson<BenchStatus>(BENCH.status, STATUS_POLL_MS)
  const setsN = useStore(x => x.skillsetsN)
  const setIndex = useJson<Record<string, { persona: string[]; scenario: string[] }>>('/skillsets/index')
  useEffect(() => { if (setsN) setIndex.reload() }, [setsN])  // eslint-disable-line react-hooks/exhaustive-deps
  const nextPersona = useStore(x => pickedPersona(x, usePicks.getState()))
  const contact = useStore(x => ((x.health.robot || {}) as any).power?.contact), contactInfo = useStore(x => x.setup.contact as any)
  const matrix = useCallback((e: Entry): MatrixRow | undefined => {
    const st = status.data
    if (!st) return undefined
    const id = e.skill || e.id
    return { robot: robotCell(st.skills[id]?.rehearsal, st.now, st.max_age_s), play: playCell(st.plays[e.name], st.now) }
  }, [status.data])

  // the view: the console's one renderer, solo while the viewer is open
  useEffect(() => {
    if (!host.current) return
    bench3.open(host.current); player.onTime = (tt, p) => { setT(tt); setPlaying(p) }
    return () => { player.stop(); bench3.close() }
  }, [player])
  useEffect(() => { if (model) robotView.load(model).then(() => { bench3.home(); robotView.markDirty() }) }, [model])

  // a new skill (or version): its starting settings are what the robot uses now (M6)
  useEffect(() => {
    if (!skill || !cat.data) { setS(null); return }
    setS(robotDefaults(skill, cat.data.speed, cat.data.scenes, liveRef.current)); pickBox(null); setErr(null)
  }, [skill, cat.data])
  // from where the robot stands: its joints, taken once, when the feed first has them
  useEffect(() => { if (s?.start === 'robot' && !s.joints && live) set({ joints: live }) }, [s?.start, !!s?.joints, !!live])  // eslint-disable-line react-hooks/exhaustive-deps
  const robotNow = useMemo(() => skill && cat.data && s ? { ...robotDefaults(skill, cat.data.speed, cat.data.scenes, s.joints || null) } : null, [skill, cat.data, s])
  const custom = s && robotNow ? customOf(s, robotNow) : []
  const backToRobot = () => skill && cat.data && setS(robotDefaults(skill, cat.data.speed, cat.data.scenes, liveRef.current))

  const spec = useMemo(() => skill && cat.data && s ? specOf(skill, cat.data.scenes, s) : null, [skill, cat.data, s])
  const key = specKey(spec)
  const tapeNow = !!skill && !!s && entry?.twin === 'tape' && isSavedTape(skill, s) && !twinFor.has(key)
  // (the saved tape: shown as itself at the saved settings, and the preview's base at any other speed)
  const tape = useJson<Tape>(entry?.twin === 'tape' && skillId ? BENCH.tape(skillId) : null)
  const slot = runs[key] || null

  // live while the robot plays: the ghost at the plan's time (this settings' run: the one played from this page)
  useEffect(() => {
    if (!playingNow) { if (robotView.soloLive) { bench3.live(false); player.seek(player.t) } return }
    player.pause()
    const f = slot?.frames
    bench3.live(true, f && prog && prog.gesture === entry?.name ? bench3.jointsAt(f, prog.t_plan) : null)
  }, [playingNow, prog?.t_plan, slot?.frames])  // eslint-disable-line react-hooks/exhaustive-deps

  // a twin run of these settings, a moment after the last change (one at a time: it replaces one still running)
  useEffect(() => {
    if (!spec || tapeNow || !entry?.twin || slot) return
    const h = setTimeout(async () => {
      try {
        setErr(null)
        const { id } = await postJson<{ id: string }>(BENCH.runs, { mode: 'run', spec, replace: true })
        setPolling({ id, key })
      } catch (e) { setErr(String((e as Error).message || e)) }
    }, SETTLE_MS)
    return () => clearTimeout(h)
  }, [key, tapeNow, entry?.twin, !!slot])  // eslint-disable-line react-hooks/exhaustive-deps

  // read the run as it goes: its scene first, its frames as they come
  useEffect(() => {
    if (!polling) return
    let n = 0, frames = emptyFrames(), alive = true
    const tick = async () => {
      try {
        const v = await (await fetch(BENCH.run(polling.id, n))).json() as RunView
        if (!alive) return
        const f = v.frames
        frames = { ...frames, n: f.n, time: frames.time.concat(f.time), q: frames.q.concat(f.q), base: frames.base.concat(f.base), b: frames.b.concat(f.b) }
        n = frames.time.length
        setRuns(x => ({ ...x, [polling.key]: { view: { ...v, scene: v.scene || x[polling.key]?.view.scene || null }, frames } }))
        if (v.state === 'running') setTimeout(tick, RUN_POLL_MS)
        else setPolling(p => p?.id === polling.id ? null : p)
      } catch (e) { if (alive) { setErr(String(e)); setPolling(null) } }
    }
    tick()
    return () => { alive = false }
  }, [polling])

  // what the view shows: the saved tape; this settings' finished run; else for a gesture the preview at the slider's
  // speed; else this settings' run as it comes in; or (while that starts) the last thing shown
  const tapeSc = useMemo(() => tape.data ? tapeScene(tape.data) : null, [tape.data])
  const tapeShow = useMemo<Showing | null>(() => tape.data ? { skill: skillId, id: 'tape:' + tape.data.skill, scene: tapeSc, frames: tape.data.frames,
    live: false, factor: 1, times: tape.data.times || null, preview: false } : null, [tape.data, tapeSc, skillId])
  const rehearsed = slot?.view.state === 'done' ? slot : null
  // the preview's base: the newest finished run of these settings at another speed, else the saved tape
  const other = useMemo(() => Object.values(runs).filter(x => x.view.state === 'done' && x.view.result?.timing.factor != null
    && sameButSpeed(x.view.spec, spec)).sort((a, b) => (b.view.ended || 0) - (a.view.ended || 0))[0] || null, [runs, spec])
  const speedNow = s?.speed ?? null
  const fNow = skill?.speed_info && speedNow != null && cat.data ? limitedBy(skill.speed_info, cat.data.speed, speedNow).factor : null
  const preview = useMemo<Showing | null>(() => {
    const base = other ? showRun(skillId, other) : tapeShow
    if (!base || fNow == null || !(fNow > 0)) return null
    const k = fNow / base.factor
    return { ...base, id: 'preview:' + base.id, frames: retimeFrames(base.frames, base.factor, fNow), factor: fNow, preview: true, live: false,
      times: base.times && Object.fromEntries(Object.entries(base.times).map(([n, x]) => [n, x == null ? x : x * k])) }
  }, [other, tapeShow, fNow, skillId])
  const now: Showing | null = tapeNow ? tapeShow : rehearsed ? showRun(skillId, rehearsed)
    : skill?.kind === 'gesture' && preview ? preview : slot ? showRun(skillId, slot) : null
  const last = useRef<Showing | null>(null)
  if (now) last.current = now
  const view = now || (last.current?.skill === skillId && skillId ? last.current : null)
  const result = !tapeNow && slot?.view.state === 'done' ? slot.view.result : null
  const hot = useMemo(() => {
    const r = result
    return [...pairNames(r?.cause?.pair), ...pairNames(r?.cause?.hit), ...(r?.contacts || []).flatMap(pairNames), ...(r?.clearance?.worst || []).flatMap(w => pairNames(w.pair))]
  }, [result])
  useEffect(() => { bench3.setScene(view?.scene || null, hot) }, [view?.scene, hot])
  useEffect(() => { bench3.setBoxes(s?.obstacles || [], boxNames(hot), box) }, [s?.obstacles, hot, box])
  // a new thing to show starts playing from its beginning; more frames of the same one carry on; the same preview at
  // another speed carries on from the same moment of the motion
  const viewId = view?.id
  const loaded = useRef<string | null>(null)
  useEffect(() => {
    player.load(view?.frames || null, !!view?.live, !!view?.preview && loaded.current === view?.id)
    loaded.current = view?.id || null
  }, [view?.frames, view?.live, player])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (viewId) { player.seek(0); player.play() } else player.stop() }, [viewId, player])
  useEffect(() => {
    bench3.onDrag = (name, x, y, done) => { if (done) setS(v => v && { ...v, obstacles: v.obstacles.map(o => o.name === name ? { ...o, x: +x.toFixed(3), y: +y.toFixed(3) } : o) }) }
    bench3.onPick = name => pickBox(name)
    return () => { bench3.onDrag = null; bench3.onPick = null }
  }, [])

  const shown: Shown = !entry ? { kind: 'none', why: cat.err || 'Loading the skills…' }
    : !entry.twin ? { kind: 'none', why: entry.why_no_twin || 'No twin run for this skill yet.' }
      : !skill || !s ? { kind: 'none', why: det.err || 'Loading the skill…' }
        : !spec ? { kind: 'none', why: 'No look yet: nothing to show around the robot.' }
          : tapeNow ? (tape.err ? { kind: 'error', why: tape.err } : { kind: 'tape', rates: rateText(tape.data?.rates), duration_s: tape.data?.duration_s || 0 })
            : err ? { kind: 'error', why: err }
              : slot?.view.state === 'done' && slot.view.result ? { kind: 'run', result: slot.view.result }
                : slot?.view.state === 'error' ? { kind: 'error', why: slot.view.error || 'the twin run ended without a result' }
                  : { kind: 'running', doing: slot?.view.progress.doing || 'starting', sim_s: slot?.view.progress.sim_s }

  // Play on robot: the server's checks for this settings' finished run
  const done = !tapeNow && slot?.view.state === 'done' && slot.view.result?.verdict === 'pass' ? slot : null
  const play = useJson<PlayState>(done ? BENCH.play(done.view.id) : null, PLAY_POLL_MS)
  const playWhy = tapeNow ? 'the view shows the saved tape: run it in the twin first' : !done ? 'no passing twin run of these settings yet' : null
  const end = player.end, phases = view?.times
  const tone = toneOf(shown)
  const label = view?.preview ? `preview at ${fmt(speedNow, 2)} rad/s · not rehearsed${shown.kind === 'running' ? ' · rehearsing in the twin…' : ''}`
    : shown.kind === 'running' ? 'running in the twin…' : shown.kind === 'tape' ? 'saved tape' : shown.kind === 'run' ? 'twin run'
      : shown.kind === 'none' && entry && !entry.twin ? 'no twin run for this skill yet' : ''
  // this skill's status for the robot now (M6): this settings' checks when rehearsed, else the newest rehearsal on disk
  const stRow = entry && status.data ? matrix(entry) : undefined
  const failed = play.data?.checks.find(c => !c.ok)
  const cv = contactView(contact, contactInfo)
  const statusLines: StatusLine[] = !entry || !entry.twin ? [] : [
    { k: 'rehearsed', cell: done && play.data ? { level: failed && ['rehearsed', 'passed', 'robot caps', 'from here'].includes(failed.name) ? 'warn' : 'ok',
        text: failed && ['rehearsed', 'passed', 'robot caps', 'from here'].includes(failed.name) ? `${failed.name}: ${failed.why}` : 'these settings, passed, fresh',
        title: 'The twin rehearsal Play on robot asks for' }
      : stRow?.robot || { level: 'none', text: '—', title: '' },
      fix: custom.length ? { label: 'use what the robot uses', act: backToRobot } : undefined },
    { k: 'speed', cell: { level: 'ok', text: cat.data?.speed.mode ? `${cat.data.speed.mode} · ${fmt(cat.data.speed.robot, 2)} rad/s` : '—', title: 'The console\'s speed setting: what the robot runs at' },
      fix: { label: 'change', act: () => goTo('robot/settings/speed') } },
    { k: 'contact', cell: { level: cv.level === 'ok' ? 'ok' : 'warn', text: cv.text, title: cv.title }, fix: cv.level === 'ok' ? undefined : { label: 'Robot → Settings', act: () => goTo('robot/settings/contact') } },
    ...(stRow && stRow.play.level !== 'none' ? [{ k: 'last play', cell: stRow.play }] : []),
  ]
  // the reverse link (M6b): which persona / scenario skill sets offer this gesture to the brain, and add it to the
  // persona the next session uses (the full drawer: Session -> Skills)
  if (entry && entry.kind === 'gesture') {
    const id = `gesture:${entry.name}`, sets = setsOf(setIndex.data, id)
    const inNext = !!nextPersona && sets.persona.includes(nextPersona.id)
    statusLines.push({ k: 'in sets', cell: { level: sets.persona.length && sets.scenario.length ? 'ok' : 'none',
      text: sets.persona.length || sets.scenario.length ? `persona: ${sets.persona.join(', ') || '—'} · scenario: ${sets.scenario.join(', ') || '—'}` : 'in no skill set',
      title: 'The brain is offered a gesture only when the scenario and the persona both have it (Session → Skills)' },
      fix: nextPersona && !inNext ? { label: `add to ${short(nextPersona.name)}`, act: () => send({ cmd: 'skillset_edit', side: 'persona', id: nextPersona.id, add: [id], watched: { [id]: false } }) }
        : { label: 'Session → Skills', act: () => goTo('setup/skills') } })
  }
  return <div className="bz-body bz-bench">
    <SkillList entries={entries} picked={entryId} pick={setEntryId} matrix={matrix} />
    <div className="bz-bench-mid">
      <div className="bz-bench-view" ref={host} onDoubleClick={() => bench3.home()}>
        {!robotView.model && <div className="wmsg">{model ? 'Loading the robot model…' : 'Waiting for the console…'}</div>}
        {s && skill && <Obstacles s={s} set={set} picked={box} pick={pickBox} fresh={stem => freeName(s.obstacles, stem)} />}
        {playingNow && <div className="bz-bench-live">LIVE · the robot (ghost: the twin's plan)</div>}
        <div className={'bz-bench-state ' + (view?.preview ? 'warn' : tone)} title={view?.preview ? 'The motion on the clock this speed gives it, '
          + 'before a twin run at this speed has finished: the rehearsal decides what the robot may play' : undefined}>{label}</div>
      </div>
      <div className="bz-bench-transport">
        <button className="ghost" disabled={!view} onClick={() => playing ? player.pause() : player.play()}>{playing ? 'Pause' : 'Play'}</button>
        <button className="ghost" disabled={!view} onClick={() => { player.seek(0); player.play() }} title="From the start">Replay</button>
        <div className="bz-bench-scrub">
          <input type="range" min={0} max={end || 1} step={0.05} value={t} disabled={!view} onChange={e => { player.pause(); player.seek(+e.target.value) }} aria-label="Time" />
          {phases && end > 0 && <div className="bz-bench-marks">{[phases.lead_in_s, (phases.lead_in_s || 0) + (phases.clip_s || 0)].map((x, i) =>
            x ? <i key={i} style={{ left: `${(x / end) * 100}%` }} title={i ? 'the way back starts' : 'the gesture starts'} /> : null)}</div>}
        </div>
        <span className="num bz-bench-time" title="Real time">{fmt(t, 1)} / {fmt(end, 1)} s</span>
      </div>
    </div>
    <aside className="bz-detail bz-bench-panel" aria-label="The skill">
      {!entry ? <p className="hint">{cat.err || 'Loading the skills…'}</p> : <>
        <header className="bz-bench-title"><div><small>{KIND_WORDS[chipOf(entry)]}{entry.brain ? ' · the brain can call it' : ''}</small><h3>{entry.name}</h3></div></header>
        {entry.summary && <p className="bz-reason">{entry.summary}</p>}
        {statusLines.length > 0 && <StatusBox lines={statusLines} />}
        <OutcomeBox shown={shown} onTwin={tapeNow ? () => setTwinFor(x => new Set(x).add(key)) : undefined} />
        {skill && s && cat.data && <>
          <PlayBox play={play.data} why={playWhy} lost={lost} onPlay={() => done && spec && send({ cmd: 'skill_play', run: done.view.id, spec })}
            live={playingNow ? `Playing on the robot${prog ? `: ${prog.state}, ${fmt(prog.t_plan, 1)} of ${fmt(prog.duration_s, 1)} s planned` : ''}. The view is the real robot; the ghost is the twin's plan. PAUSE / STOP as always.` : null} />
          <p className={'bz-reason bz-bench-custom' + (custom.length ? ' warn' : '')} data-custom={custom.length ? 'yes' : 'no'}>{custom.length
            ? <>custom: not what the session uses ({custom.join(', ')}) <button className="bz-link" onClick={backToRobot}>back to what the robot uses</button></>
            : <span className="hint">What the robot uses now: {cat.data.speed.mode || 'its'} speed {fmt(cat.data.speed.robot, 2)} rad/s{skill.kind === 'gesture' ? ', from where it stands' : ''}, {s.space === 'around' ? 'its latest look' : 'the empty space (no look yet)'}.</span>}</p>
          <details className="bz-bench-adv" open={custom.length > 0}><summary>Advanced: space, speed, parameters</summary>
            <SpaceBox kind={skill.kind === 'gesture' ? 'gesture' : 'action'} scenes={cat.data.scenes} s={s} set={set} live={live} />
            <SpeedBox skill={skill} scale={cat.data.speed} s={s} set={set} />
            <ParamsBox skill={skill} s={s} set={set} />
          </details>
        </>}
        <AboutBox entry={entry} version={skillId} pickVersion={setVersion} open={id => setEntryId(entries.find(e => e.id === id || e.name === id)?.id || entryId)} />
      </>}
    </aside>
  </div>
}
