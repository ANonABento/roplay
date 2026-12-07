/* Replay's pictures: the eyes' look (head image, depth, masks, the fitted scene projected into it), the
   3-D scene (robot, table / bin / items, the gate's obstacles and unseen space, LiDAR and depth points, the
   rehearsed and real arm replayed with the flange's path), and one joint's real run against its rehearsal. */
import { useEffect, useMemo, useRef, useState } from 'react'
import { robotView, type RunScene } from '../robot3d'
import { prefs, useStore } from '../store'
import { itemAt, jointsAt, keepoutVolume, span, stageAt, type GateFile, type Traj, type TrajFile } from '../planview'
import { onRehClock, series, stageSpans, type Snap } from '../replay'
import { Seg } from './util'
import type { Times } from '../timing'

export interface LookDetail {
  stamp: string; when: string; phrase?: string; chosen?: string; scene?: any; result?: any; error?: string
  files: Record<string, boolean>; joints?: Record<string, number> | null
  view?: { T: number[][]; intrinsics: number[]; size: [number, number]; lens: number[] | null; frame: string }
  overlay?: { name: string; kind: 'table' | 'bin' | 'item' | 'obstacle'; lines: number[][][] }[]
  masks?: { name: string; px: number; color: string; at: number[] | null }[]
  surfaces?: any[]; regions?: any[]; look?: any; times?: Times | null
}

const pref = <T,>(k: string, d: T) => prefs.get('rp:' + k, d)
function usePref<T>(k: string, d: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => pref(k, d))
  return [v, (x: T) => { setV(x); prefs.set('rp:' + k, x) }]
}
const Tg = ({ on, set, children, title, disabled }: { on: boolean; set: (v: boolean) => void; children: React.ReactNode; title?: string; disabled?: boolean }) =>
  <button className={'tg hit' + (on ? ' on' : '')} disabled={disabled} title={title} onClick={() => set(!on)}>{children}</button>

/** The head image of a look with what the eyes made of it on top. */
export function LookImage({ look }: { look: LookDetail | null }) {
  const [img, setImg] = usePref<'color' | 'depth' | 'marked'>('img', 'color')
  const [masks, setMasks] = usePref('masks', true)
  const [fit, setFit] = usePref('fit', true)
  const [obst, setObst] = usePref('obstImg', false)
  if (!look) return <div className="rp-empty hint">No eyes look for this entry.</div>
  const [w, h] = look.view?.size || [640, 400], f = look.files
  const src = `/replay/look/${look.stamp}/` + (img === 'depth' ? 'depth.png' : img === 'marked' ? 'marked.png' : 'color.jpg')
  const col = (k: string, name: string) => k === 'table' ? '#a16207' : k === 'bin' ? '#3b4fd8' : k === 'obstacle' ? '#9e5c4c' : name === look.chosen ? '#dc2626' : '#f97316'
  return <div className="rp-look">
    <div className="rp-tools">
      <Seg value={img} onChange={setImg} options={[['color', 'Colour', 'The head colour image the eyes used'], ['depth', 'Depth', 'The head depth (registered to colour), near red -> far blue, 0.3-2.5 m; black: no reading'], ['marked', 'marked.png', "The eyes' own picture (the chosen item red)"]]} />
      <Tg on={masks} set={setMasks} disabled={!f.masks} title="The segmenter's masks (the chosen one red)">Masks</Tg>
      <Tg on={fit} set={setFit} disabled={!look.overlay} title="The fitted table, bin and items, projected back into the image with the view's own pose and the head camera's lens: where they land against the pixels is the fit's error">Fit</Tg>
      <Tg on={obst} set={setObst} disabled={!look.overlay?.some(o => o.kind === 'obstacle')} title="The seen obstacles (boxes from depth), projected">Obstacles</Tg>
      <span className="hint mono">{look.when}{look.phrase ? ` · “${look.phrase}” → ${look.chosen}` : ''}</span>
    </div>
    <div className="rp-img" style={{ aspectRatio: `${w} / ${h}` }}>
      {(img !== 'marked' || f.marked) ? <img src={src} alt="" /> : <div className="hint">no marked.png</div>}
      {masks && f.masks && img !== 'marked' && <img src={`/replay/look/${look.stamp}/masks.png`} alt="" />}
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
        {(look.overlay || []).filter(o => (fit && o.kind !== 'obstacle') || (obst && o.kind === 'obstacle')).map((o, i) => <g key={i} stroke={col(o.kind, o.name)} fill="none" strokeWidth={o.kind === 'item' ? 1.6 : 1.1} opacity={o.kind === 'obstacle' ? .7 : 1}>
          {o.lines.map((l, j) => <polyline key={j} points={l.map(p => p.join(',')).join(' ')} vectorEffect="non-scaling-stroke" />)}
          {o.kind === 'item' && fit && <text x={o.lines[0][0][0]} y={o.lines[0][0][1] - 4} fill={col(o.kind, o.name)} stroke="none" fontSize="10" fontFamily="JetBrains Mono, monospace">{o.name}</text>}
        </g>)}
        {masks && img !== 'marked' && (look.masks || []).filter(m => m.at).map(m => <text key={m.name} x={m.at![0]} y={Math.max(9, m.at![1] - 2)} fill={m.color} fontSize="9" textAnchor="middle" fontFamily="JetBrains Mono, monospace" stroke="#fff" strokeWidth={2.5} paintOrder="stroke">{m.name}</text>)}
      </svg>
    </div>
    <div className="hint rp-cap">{look.view ? `Projection: the view's T (${look.view.frame}), intrinsics ${look.view.intrinsics.map(v => v.toFixed(1)).join(' ')}, lens ${look.view.lens ? 'k1..k3 of the profile' : 'none (pinhole)'}.` : 'This look wrote no view (no projection).'}</div>
  </div>
}

/** The run's arm on one joint: the rehearsal (blue) and the real run (red), the real run put on the
 *  rehearsal's clock stage by stage (same fraction of each stage). */
export function JointChart({ traj }: { traj: TrajFile }) {
  const reh = traj.rehearsal!, real = traj.real
  const joints = reh.names.filter(n => /arm_[lr]_joint/.test(n))
  const [j, setJ] = useState(joints[0] || '')
  const joint = joints.includes(j) ? j : joints[0]
  const W = 600, H = 130, [t0, t1] = span(reh)
  const a = useMemo(() => series(reh, joint), [reh, joint])
  const b = useMemo(() => {
    if (!real) return []
    const k = real.names.indexOf(joint)
    if (k < 0) return []
    return onRehClock(reh, real).map(([t, i]) => [t, real.q[i][k]] as [number, number | null]).filter((p): p is [number, number] => p[1] != null)
  }, [reh, real, joint])
  const all = a.concat(b).map(p => p[1]), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * .1 || .05
  const X = (t: number) => (t - t0) / ((t1 - t0) || 1) * W, Y = (q: number) => H - (q - lo + pad) / (hi - lo + 2 * pad) * H
  const path = (s: [number, number][]) => s.map(([t, q], i) => `${i ? 'L' : 'M'}${X(t).toFixed(1)},${Y(q).toFixed(1)}`).join('')
  const bands = stageSpans(reh).filter(s => s.name !== 'idle')
  return <div className="rp-chart">
    <div className="rp-tools"><select value={joint} onChange={e => setJ(e.target.value)} aria-label="Joint">{joints.map(n => <option key={n}>{n}</option>)}</select>
      <span className="hint mono"><b style={{ color: '#3b4fd8' }}>— rehearsal</b>{real ? <> · <b style={{ color: '#dc2626' }}>— real (measured; each sample at its nearest rehearsed point)</b></> : ' · no real run'} · {lo.toFixed(2)} … {hi.toFixed(2)} rad</span></div>
    <svg viewBox={`0 0 ${W} ${H + 14}`} preserveAspectRatio="none">
      {bands.map((s, i) => <g key={i}><rect x={X(s.t0)} y={0} width={Math.max(0, X(s.t1) - X(s.t0))} height={H} fill={i % 2 ? '#f4f4f5' : '#fafafa'} />
        <text x={X(s.t0) + 2} y={H + 11} fontSize="8" fill="#71717a" fontFamily="JetBrains Mono, monospace">{s.name.split(':')[1] || s.name}</text></g>)}
      <path d={path(a)} stroke="#3b4fd8" fill="none" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
      {b.length > 1 && <path d={path(b)} stroke="#dc2626" fill="none" strokeWidth={1.2} strokeDasharray="4 2" vectorEffect="non-scaling-stroke" />}
    </svg>
  </div>
}

const GHOST = { rehearsal: 0x3b4fd8, real: 0xdc2626 }
const FLANGE = (tr: Traj) => tr.names.some(n => n.includes('arm_l_')) ? 'arm_l_end_link' : 'arm_r_end_link'

/** The 3-D scene of a run (robot3d.ts, frames in replay.py). */
export function Replay3D({ scene, chosen, gate, flags, traj, still, lookStamp, snaps }: {
  scene: RunScene | null; chosen: string | null; gate: GateFile | null; flags: { obstacles: string[]; unseen: boolean }
  traj: TrajFile | null; still: Record<string, number> | null; lookStamp: string | null; snaps: Snap[]
}) {
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model)
  const [ready, setReady] = useState(false)
  const [showObst, setShowObst] = usePref('obst3d', true)
  const [showUnseen, setShowUnseen] = usePref('unseen3d', false)
  const [showLidar, setShowLidar] = usePref('lidar', true)
  const [showDepth, setShowDepth] = usePref('depth3d', false)
  const [showPath, setShowPath] = usePref('path', true)
  const [snap, setSnap] = useState<string>('')
  const [lidarNote, setLidarNote] = useState<string>('')
  const [which, setWhich] = useState<'rehearsal' | 'real'>('rehearsal')
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const snapName = snap || snaps[snaps.length - 1]?.name || ''

  useEffect(() => { robotView.mount(host.current); robotView.viewFrom('work'); return () => { robotView.mount(null); robotView.home() } }, [])
  useEffect(() => { if (model) robotView.load(model).then(() => setReady(!!robotView.model)) }, [model])
  useEffect(() => () => {
    robotView.setScene(null); robotView.setGate(null); robotView.setGhost(false); robotView.setGhostPose(null); robotView.setGhostColor(GHOST.rehearsal)
    for (const k of ['lidar', 'depth', 'path_rehearsal', 'path_real']) k.startsWith('path') ? robotView.setPath(k, null) : robotView.setCloud(k, null)
    robotView.setStill(null)
  }, [])
  useEffect(() => { if (ready) robotView.setStill(still) }, [ready, still])
  useEffect(() => { robotView.setScene(scene, { chosen, labels: true }) }, [scene, chosen])
  const obstacles = gate?.obstacles ?? scene?.obstacles ?? []
  useEffect(() => { robotView.setGate(obstacles.length || gate?.keepout ? { obstacles, keepout: gate?.keepout ?? null } : null, flags.obstacles, flags.unseen) }, [gate, scene, flags])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { robotView.showGate({ obstacles: showObst, unseen: showUnseen }) }, [showObst, showUnseen, gate, scene])

  useEffect(() => {  // LiDAR: both chassis sweeps of a snapshot, base_link
    if (!showLidar || !snapName) { robotView.setCloud('lidar', null); return }
    let live = true
    fetch('/replay/lidar/' + snapName).then(async r => { if (!r.ok) throw new Error(String(r.status)); const n = r.headers.get('X-Note'); const b = await r.arrayBuffer(); return [b, n] as const })
      .then(([b, n]) => { if (!live) return; robotView.setCloud('lidar', new Float32Array(b), { size: 2 }); try { const x = JSON.parse(n || '{}'); setLidarNote(`${x.points} pts · ${Object.entries(x.from || {}).map(([k, v]) => `${k}: ${v}`).join(', ')}`) } catch { setLidarNote('') } })
      .catch(e => live && setLidarNote('LiDAR not readable: ' + e))
    return () => { live = false }
  }, [showLidar, snapName])
  useEffect(() => {  // the look's depth, floor frame
    if (!showDepth || !lookStamp) { robotView.setCloud('depth', null); return }
    let live = true
    fetch(`/replay/look/${lookStamp}/cloud.bin`).then(r => r.ok ? r.arrayBuffer() : null).then(b => { if (live) robotView.setCloud('depth', b ? new Float32Array(b) : null, { floor: true, color: 0x0d9488, size: 2 }) })
    return () => { live = false }
  }, [showDepth, lookStamp])

  const tr: Traj | undefined = traj?.[which] || undefined
  const [t0, t1] = tr ? span(tr) : [0, 0]
  useEffect(() => { setWhich('rehearsal'); setPlaying(false); setT(traj?.rehearsal ? span(traj.rehearsal)[0] : 0) }, [traj])
  useEffect(() => {  // the flange's path: rehearsal blue, real red (FK on the model, every 0.2 s)
    for (const k of ['rehearsal', 'real'] as const) {
      const x = traj?.[k]
      if (!ready || !showPath || !x || !x.t.length) { robotView.setPath('path_' + k, null); continue }
      const samples: Record<string, number>[] = []
      for (let s = x.t[0]; s <= x.t[x.t.length - 1]; s += 0.2) samples.push(jointsAt(x, s))
      robotView.setPath('path_' + k, robotView.linkPath(samples, FLANGE(x)), GHOST[k])
    }
  }, [ready, traj, showPath])
  useEffect(() => {
    if (!ready || !tr) { robotView.setGhost(false); return }
    robotView.setGhostColor(GHOST[which], which === 'real' ? .28 : .22)
    robotView.setGhostPose(jointsAt(tr, t)); robotView.setGhost(true)
    if (tr.item) robotView.setItemPose(tr.item.name, itemAt(tr, t))
  }, [ready, tr, t, which])
  useEffect(() => { const n = tr?.item?.name; return () => { if (n) robotView.setItemPose(n, null) } }, [tr])
  const tRef = useRef(t); tRef.current = t
  useEffect(() => {
    if (!playing || !tr) return
    let raf = 0, last = performance.now()
    const step = (now: number) => { const nt = tRef.current + (now - last) / 1000 * speed; last = now; if (nt >= t1) { setT(t1); setPlaying(false); return } setT(nt); raf = requestAnimationFrame(step) }
    raf = requestAnimationFrame(step); return () => cancelAnimationFrame(raf)
  }, [playing, tr, speed, t1])

  const [tool, st] = tr ? stageAt(tr, t) : ['', '']
  const snapInfo = snaps.find(s => s.name === snapName)
  return <div className="pbody sim rp-3d" ref={host}>
    {!model && <div className="ov"><b>No robot model</b><p>static/g2_model-*.json is missing (scripts/console_model.py).</p></div>}
    {tr && <div className={'pv-stage ' + (which === 'real' ? 'real' : '')}><small>{which === 'real' ? 'REAL (measured)' : 'REHEARSAL (twin)'}</small><b>{tool ? `${tool} · ${st}` : st}</b></div>}
    <div className="rp-3dtools" onPointerDown={e => e.stopPropagation()}>
      <Tg on={showObst} set={setShowObst} disabled={!obstacles.length} title="The eyes' obstacles (boxes from depth) the rehearsal kept 20 mm from; red = refused near">Obstacles {obstacles.length}{flags.obstacles.length ? ' !' : ''}</Tg>
      <Tg on={showUnseen} set={setShowUnseen} disabled={!gate?.keepout} title={gate?.keepout ? `Space within reach the camera never saw: ${keepoutVolume(gate.keepout).toFixed(2)} m³ (${gate.keepout.res * 100} cm cells, floor frame); the rehearsal may not enter` : 'No unseen-space grid (only pick_place runs from 12-05 write one: <run>.gate.json)'}>Unseen{flags.unseen ? ' !' : ''}</Tg>
      <Tg on={showDepth} set={setShowDepth} disabled={!lookStamp} title="The look's head depth as points (teal), floor frame, read as the eyes read it (robot not cut out)">Depth pts</Tg>
      <Tg on={showLidar} set={setShowLidar} disabled={!snaps.length} title="Both chassis LiDARs' saved sweeps, in base_link via the snapshot's sensor_extrinsics; coloured by height">LiDAR</Tg>
      {showLidar && snaps.length > 0 && <select value={snapName} onChange={e => setSnap(e.target.value)} aria-label="LiDAR snapshot">{snaps.map(s => <option key={s.name} value={s.name}>{s.name}{s.when ? ' · ' + s.when.slice(5, 16) : ''}</option>)}</select>}
      <Tg on={showPath} set={setShowPath} disabled={!traj} title="The flange's path (arm_*_end_link, forward kinematics on the model): rehearsal blue, real red">Path</Tg>
      <span className="seg" title="Camera: over the shoulder at the table / straight down / from the right side (heights)">
        {(['work', 'top', 'side'] as const).map(v => <button key={v} onClick={() => robotView.viewFrom(v)}>{v === 'work' ? 'Table' : v === 'top' ? 'Top' : 'Side'}</button>)}</span>
    </div>
    <div className="pv-bar" onPointerDown={e => e.stopPropagation()}>
      <div className="pv-row pv-msg">Frame: base_link. Scene, gate, depth: floor frame (base_link − 40.8 mm in z). {showLidar && snapInfo ? `LiDAR ${snapInfo.name} taken ${snapInfo.when || '?'}: one moment, not this run's (the base stood still on 12-05). ${lidarNote}` : ''}</div>
      {tr && <div className="pv-row">
        <button className="tg hit" onClick={() => { if (t >= t1) setT(t0); setPlaying(!playing) }}>{playing ? 'Pause' : 'Play'}</button>
        <input className="pv-scrub" type="range" min={t0} max={t1} step={0.02} value={t} onChange={e => { setPlaying(false); setT(+e.target.value) }} aria-label="Time" />
        <span className="pv-time">{(t - t0).toFixed(1)} / {(t1 - t0).toFixed(1)} s</span>
        <select value={speed} onChange={e => setSpeed(+e.target.value)} aria-label="Speed">{[0.5, 1, 2, 4, 8].map(s => <option key={s} value={s}>{s}×</option>)}</select>
        <div className="seg">
          <button className={which === 'rehearsal' ? 'on' : ''} onClick={() => { setWhich('rehearsal'); setPlaying(false); setT(span(traj!.rehearsal!)[0]) }}>Rehearsal</button>
          <button className={which === 'real' ? 'on' : ''} disabled={!traj?.real} onClick={() => { setWhich('real'); setPlaying(false); setT(span(traj!.real!)[0]) }}>Real</button>
        </div>
      </div>}
    </div>
  </div>
}
