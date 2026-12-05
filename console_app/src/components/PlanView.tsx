/* Plan view, inside the 3D Sim: what the program believes and plans before a real pick. An eyes look
   ($ROPLAY_DATA/eyes/<stamp>: scene.yaml + marked.png) is drawn around the live robot -- table, bin,
   each item labelled, the chosen one orange (marked.png itself: the Cameras pane's Eyes view); a pick_place run made from
   that look (a1 log + .traj.json) replays as a ghost arm over the live one: the rehearsal's twin path,
   or, after a real run, the measured joints. What the rehearsal's gate checked against is drawn too (the run's
   .gate.json): the eyes' obstacles as see-through boxes, red when the rehearsal was refused near one, and
   the unseen space it kept out of as a faint hatched volume; a toggle each. Read-only: nothing here moves the robot. */
import { useEffect, useMemo, useRef, useState } from 'react'
import { robotView, type RunScene } from '../robot3d'
import { prefs } from '../store'
import { fmtStamp, gateFlags, itemAt, jointsAt, keepoutVolume, runUrl, span, stageAt, type GateFile, type Look, type LookEntry, type Traj, type TrajFile } from '../planview'

const SPEEDS = [0.5, 1, 2, 4]
const GHOST = { rehearsal: 0x3b4fd8, real: 0xdc2626 }

export function PlanView({ on }: { on: boolean }) {
  const [looks, setLooks] = useState<LookEntry[] | null>(null)
  const [stamp, setStamp] = useState<string | null>(null)  // null: the newest look
  const [look, setLook] = useState<Look | null>(null)
  const [runPick, setRunPick] = useState<string | null>(null)  // null: the look's newest run
  const [traj, setTraj] = useState<TrajFile | null>(null)
  const [runScene, setRunScene] = useState<RunScene | null>(null)  // the scene the run itself logged
  const [flags, setFlags] = useState<{ obstacles: string[]; unseen: boolean }>({ obstacles: [], unseen: false })  // what its gate refused
  const [gate, setGate] = useState<GateFile | null>(null)  // what its gate checked against (<run>.gate.json)
  const [showObst, setShowObst] = useState<boolean>(() => prefs.get('planObstacles', true))
  const [showUnseen, setShowUnseen] = useState<boolean>(() => prefs.get('planUnseen', true))
  const [which, setWhich] = useState<'rehearsal' | 'real'>('rehearsal')
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const [err, setErr] = useState<string | null>(null)
  const cur = stamp || looks?.[0]?.stamp || null
  const curMtime = looks?.find(l => l.stamp === cur)?.mtime

  useEffect(() => {  // the looks, every 5 s while the view is on: a new look shows up by itself
    if (!on) return
    let live = true
    const load = () => fetch('/looks').then(r => r.json()).then((x: LookEntry[]) => { if (live) { setLooks(x); setErr(null) } }).catch(e => live && setErr(String(e)))
    load(); const iv = setInterval(load, 5000)
    return () => { live = false; clearInterval(iv) }
  }, [on])
  useEffect(() => {  // the look (and the runs made from it), again every 5 s: a run shows up by itself
    if (!on || !cur) { setLook(null); return }
    let live = true
    const load = () => fetch('/looks/' + cur).then(r => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.json() })
      .then((x: Look) => live && setLook(old => old && JSON.stringify(old) === JSON.stringify(x) ? old : x)).catch(e => live && setErr(String(e)))
    load(); const iv = setInterval(load, 5000)
    return () => { live = false; clearInterval(iv) }
  }, [on, cur, curMtime])
  const run = look?.runs.find(r => r.name === runPick) || look?.runs[0] || null
  useEffect(() => {
    setTraj(null); setPlaying(false)
    if (!on || !run?.traj) return
    let live = true
    fetch(runUrl(run.traj)).then(r => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.json() })
      .then((x: TrajFile) => { if (!live) return; setTraj(x); setWhich('rehearsal'); setT(x.rehearsal ? span(x.rehearsal)[0] : 0) })
      .catch(e => live && setErr(String(e)))
    return () => { live = false }
  }, [on, run?.traj])

  useEffect(() => {  // the run's own log: the scene it moved in (what it believed; the look's file may differ)
    setRunScene(null); setFlags({ obstacles: [], unseen: false })
    if (!on || !run?.name) return
    let live = true
    fetch(runUrl(run.name)).then(r => r.ok ? r.json() : null)
      .then(x => { if (!live || !x) return; if (x.scene && typeof x.scene === 'object') setRunScene(x.scene); setFlags(gateFlags(x)) }).catch(() => {})
    return () => { live = false }
  }, [on, run?.name])
  useEffect(() => {  // what the run's gate checked against (runs before 12-05 wrote none)
    setGate(null)
    if (!on || !run?.gate) return
    let live = true
    fetch(runUrl(run.gate)).then(r => r.ok ? r.json() : null).then((x: GateFile | null) => { if (live && x) setGate(x) }).catch(() => {})
    return () => { live = false }
  }, [on, run?.gate])

  const chosen = run?.item || look?.chosen || null
  const scene = runScene || look?.scene || null
  useEffect(() => {  // the scene around the live robot: the run's own when it logged one, else the look's
    robotView.setScene(on && scene ? scene : null, { chosen, labels: true })
  }, [on, scene, chosen])
  // the obstacles: the gate file's, else the scene's own (the same boxes; a run without a gate file)
  const obstacles = useMemo(() => gate?.obstacles ?? scene?.obstacles ?? [], [gate, scene])
  const keepout = gate?.keepout ?? null
  useEffect(() => {
    robotView.setGate(on && (obstacles.length || keepout) ? { obstacles, keepout } : null, flags.obstacles, flags.unseen)
  }, [on, obstacles, keepout, flags])
  useEffect(() => { robotView.showGate({ obstacles: showObst, unseen: showUnseen }) }, [showObst, showUnseen])
  useEffect(() => () => { robotView.setGate(null); robotView.setScene(null); robotView.setGhost(false); robotView.setGhostPose(null); robotView.setGhostColor(GHOST.rehearsal) }, [])

  const tr: Traj | undefined = traj?.[which] || undefined
  const [t0, t1] = tr ? span(tr) : [0, 0]
  useEffect(() => {  // the ghost at time t
    if (!on || !tr) { robotView.setGhost(false); robotView.setGhostPose(null); robotView.setGhostColor(GHOST.rehearsal); return }
    robotView.setGhostColor(GHOST[which], which === 'real' ? .28 : .22)
    robotView.setGhostPose(jointsAt(tr, t)); robotView.setGhost(true)
    if (tr.item) robotView.setItemPose(tr.item.name, itemAt(tr, t))
    else if (chosen) robotView.setItemPose(chosen, null)
  }, [on, tr, t, which, chosen])
  useEffect(() => {  // another run or trajectory: the item it moved goes back where the scene has it
    const name = tr?.item?.name
    return () => { if (name) robotView.setItemPose(name, null) }
  }, [tr])

  const tRef = useRef(t); tRef.current = t
  useEffect(() => {  // play: the clock runs at `speed` x
    if (!playing || !tr) return
    let raf = 0, last = performance.now()
    const step = (now: number) => {
      const nt = tRef.current + (now - last) / 1000 * speed; last = now
      if (nt >= t1) { setT(t1); setPlaying(false); return }
      setT(nt); raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, tr, speed, t1])

  if (!on) return null
  const [tool, st] = tr ? stageAt(tr, t) : ['', '']
  const hasReal = !!traj?.real
  const msg = err ? `not readable: ${err}` : !looks ? 'loading looks…' : !looks.length ? 'no eyes looks yet ($ROPLAY_DATA/eyes: eyes_scene.py --local)' :
    !look ? 'loading the look…' : !look.runs.length ? `no pick_place run from this look yet: python -m roplay.runtime.g2.pick_place ${'<eyes>/' + look.stamp}/scene.yaml ${look.chosen || 'obj_N'}` :
    !run?.traj ? 'this run logged no trajectory (pick_place before 12-04)' : !traj ? 'loading the trajectory…' : null
  return <>
    {tr && <div className={'pv-stage ' + (which === 'real' ? 'real' : '')}>
      <small>{which === 'real' ? 'REAL (measured)' : 'REHEARSAL (twin)'}</small>
      <b>{tool ? `${tool} · ${st}` : st}</b>
    </div>}
    <div className="pv-bar" onPointerDown={e => e.stopPropagation()}>
      <div className="pv-row">
        <select value={stamp || ''} onChange={e => { setStamp(e.target.value || null); setRunPick(null) }} aria-label="Eyes look" title="Which eyes look: the newest by default">
          <option value="">newest look{looks?.[0] ? ': ' + fmtStamp(looks[0].stamp) : ''}</option>
          {(looks || []).map(l => <option key={l.stamp} value={l.stamp}>{fmtStamp(l.stamp)}{l.phrase ? ` · “${l.phrase}”` : ''}{l.chosen ? ` → ${l.chosen}` : ''}</option>)}
        </select>
        {look && look.runs.length > 0 && <select value={runPick || ''} onChange={e => setRunPick(e.target.value || null)} aria-label="Run" title="Which pick_place run from this look">
          <option value="">newest run</option>
          {look.runs.map(r => <option key={r.name} value={r.name}>{r.name.replace(/^a1\//, '').replace(/\.json$/, '')} · {r.item} · rehearsal {r.rehearsal_ok ? 'PASS' : 'FAIL'}{r.real ? ` · real ${r.real_ok ? 'done (unchecked)' : 'failed'}` : ''}</option>)}
        </select>}
        {look?.phrase && <span className="pv-said">“{look.phrase}” → <b>{chosen}</b></span>}
        {run && <span className={'pv-verdict ' + (run.rehearsal_ok ? 'ok' : 'bad')} title={run.why || ''}>rehearsal {run.rehearsal_ok ? 'PASS' : 'FAIL'}{run.rehearsal_ok ? '' : `: ${run.why}`}</span>}
        {run && <span className="seg" title="What the rehearsal's gate kept the robot clear of besides the table, bin and items">
          <button className={showObst ? 'on' : ''} disabled={!obstacles.length} onClick={() => { setShowObst(!showObst); prefs.set('planObstacles', !showObst) }}
            title={obstacles.length ? `The eyes' obstacles: ${obstacles.length} boxes (walls, things on the floor, table the twin leaves out); kept 20 mm or more from` + (flags.obstacles.length ? ` — refused near ${flags.obstacles.join(', ')}` : '') : 'This scene has no obstacles from depth'}>
            Obstacles {obstacles.length}{flags.obstacles.length ? ' !' : ''}</button>
          <button className={showUnseen ? 'on' : ''} disabled={!keepout} onClick={() => { setShowUnseen(!showUnseen); prefs.set('planUnseen', !showUnseen) }}
            title={keepout ? `Space within reach nobody saw: ${keepoutVolume(keepout).toFixed(2)} m³, ${keepout.res * 100} cm cells; no entry` + (flags.unseen ? ' — the rehearsal went in' : '') : run.gate ? 'The scene had no views: unseen space not checked' : 'This run wrote no gate file (pick_place before 12-05), or its scene had no views'}>
            Unseen{flags.unseen ? ' !' : ''}</button>
        </span>}
        {run?.real && <span className={'pv-verdict ' + (run.real_ok ? 'ok' : 'bad')} title={run.real_why || ''}>real {run.real_verdict || (run.real_ok ? 'done (unchecked)' : 'failed')}{run.real_ok ? '' : `: ${run.real_why || '?'}`}{run.real_safety_ok === false ? ' · safety NOT OK' : ''}</span>}
      </div>
      {msg ? <div className="pv-msg">{msg}</div> : tr && <div className="pv-row">
        <button className="tg hit" onClick={() => { if (t >= t1) setT(t0); setPlaying(!playing) }} title="Play / pause the replay">{playing ? 'Pause' : 'Play'}</button>
        <input className="pv-scrub" type="range" min={t0} max={t1} step={0.02} value={t} onChange={e => { setPlaying(false); setT(+e.target.value) }} aria-label="Time" />
        <span className="pv-time">{(t - t0).toFixed(1)} / {(t1 - t0).toFixed(1)} s</span>
        <select value={speed} onChange={e => setSpeed(+e.target.value)} aria-label="Speed">{SPEEDS.map(s => <option key={s} value={s}>{s}×</option>)}</select>
        <div className="seg" title="Replay the rehearsal in the twin, or the real run's measured joints">
          <button className={which === 'rehearsal' ? 'on' : ''} onClick={() => { setWhich('rehearsal'); setPlaying(false); setT(traj!.rehearsal ? span(traj!.rehearsal)[0] : 0) }}>Rehearsal</button>
          <button className={which === 'real' ? 'on' : ''} disabled={!hasReal} title={hasReal ? 'The real run, as measured (~20 Hz)' : 'No real run from this rehearsal'}
            onClick={() => { setWhich('real'); setPlaying(false); setT(span(traj!.real!)[0]) }}>Real</button>
        </div>
      </div>}
    </div>
  </>
}
