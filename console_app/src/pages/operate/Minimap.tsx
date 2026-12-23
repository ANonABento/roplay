/* The minimap: both LiDARs from above in a corner of the 3D world, as in a game (+x ahead = up). A click (or M) opens
   the map: a bigger view with its range, the clearance per side, the step the drive pad takes, odometry and the
   stations. The same data, checks and commands the Navigation pane had (nav.ts, rules.ts, lib/drive.ts). */
import { useEffect, useRef, useState } from 'react'
import { send } from '../../lib/link'
import { feed } from '../../lib/feed'
import { onKey } from '../../lib/safety'
import { prefs, toggleOdom, useStore } from '../../lib/store'
import { clearance, driveBlock, LIDQ, NAV, odomPose, stationBlock } from '../../lib/nav'
import { drawMap } from '../../lib/navdraw'
import { setStep, setTarget, useDrive } from '../../lib/drive'
import { stationCmd, STEPS } from '../../lib/drivelogic'
import { HoldBtn } from '../../ui/HoldBtn'
import { Seg, useTick, useWant } from '../../ui/util'

function useMap(cv: React.RefObject<HTMLCanvasElement>, range: number, names: boolean) {
  const stations = useStore(s => (s.setup.stations || {}) as Record<string, any>), boot = useStore(s => s.setup.boot as string | undefined)
  useEffect(() => {
    const el = cv.current
    if (!el) return
    let raf = 0, seen = -1
    // (the dirty flag is the Navigation pane's; several maps may draw, so each keeps its own count of sweeps drawn)
    const loop = () => { raf = requestAnimationFrame(loop); const n = Object.values(NAV.at).reduce((a, b) => a + b, 0); if (NAV.dirty || n !== seen) { seen = n; NAV.dirty = false; drawMap(el, range, stations, boot, names) } }
    seen = -1; loop()
    const ro = new ResizeObserver(() => { seen = -1 }); ro.observe(el)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [range, JSON.stringify(stations), boot, names])  // eslint-disable-line react-hooks/exhaustive-deps
  return { stations, boot }
}

export function Minimap() {
  const [big, setBig] = useState(false)
  const odom = useStore(s => s.odom)
  // the LiDARs while the map is on screen: the slow rate is enough for the corner (the drive pad asks for its own)
  useWant(() => ({ lidar: big ? LIDQ.std : LIDQ.low, odom, hz: 5 }), [big, odom])
  useEffect(() => onKey(k => {
    if (k === 'm') { setBig(b => !b); return true }
    if (k === 'escape' && big) { setBig(false); return true }
    return false
  }), [big])
  return big ? <BigMap onClose={() => setBig(false)} /> : <Corner onOpen={() => setBig(true)} />
}

function Corner({ onOpen }: { onOpen: () => void }) {
  const cv = useRef<HTMLCanvasElement>(null)
  useMap(cv, 3, false)
  useTick(500)
  const c = clearance(), near = c ? Math.min(c.front, c.back, c.left, c.right) : null
  return <button className="mmap" onClick={onOpen} onPointerDown={e => e.stopPropagation()} title="The LiDARs from above, 3 m around the robot (ahead is up). Click or M: open the map (range, stations, step)">
    <canvas ref={cv} />
    {near != null && near !== Infinity && <span className={'mmnear num' + (near < 0.3 ? ' near' : near < 0.8 ? ' mid' : '')}>{near.toFixed(2)} m</span>}
  </button>
}

/** The map with the step pad's step and the odometry stations, embedded (Places → Step pad): no close button. */
export function StepMap() { return <BigMap /> }

function BigMap({ onClose }: { onClose?: () => void }) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [range, setRange] = useState<number>(() => +prefs.get('navr', 6))
  const { stations, boot } = useMap(cv, range, true)
  const odom = useStore(s => s.odom), homing = useStore(s => s.session.homing)
  const { step, target } = useDrive()
  const [name, setName] = useState('')
  useTick(300)
  useEffect(() => { if (target && !stations[target]) setTarget(null) }, [target, stations])
  const c = clearance(), o = odomPose(), blk = driveBlock(), driving = homing === 'driving the base'
  const sbk = target && blk == null ? stationBlock(target) : null, st = target ? stations[target] : null
  const fmt = (v: number) => v === Infinity ? <b>—</b> : <b className={v < 0.3 ? 'near' : v < 0.8 ? 'mid' : ''}>{v.toFixed(2)}</b>
  const pts = Object.values(NAV.pts).reduce((n, a) => n + a.length / 3, 0), self = Object.values(NAV.self)
  const saveStation = () => { const n = name.trim().toLowerCase(), p = odomPose(); if (!/^[a-z0-9_]{1,40}$/.test(n) || !p) return; send({ cmd: 'station_save', name: n, x: p.x, y: p.y, yaw: p.yaw }); setName('') }
  return <section className="mmbig pane" onPointerDown={e => e.stopPropagation()} onWheel={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()}>
    <div className="ph"><h2>Map</h2><div className="tools">
      <Seg value={String(range) as '3' | '6' | '12'} onChange={v => { setRange(+v); prefs.set('navr', +v) }} title="Range shown" options={[['3', '3 m'], ['6', '6 m'], ['12', '12 m']]} />
      <button className={'tg hit' + (odom ? ' on' : '')} onClick={toggleOdom} title="Base position, trail and stations from odometry. Off by default: reading it costs the robot ~5 % of a core (TF)">Odometry</button>
      {onClose && <button className="ghost hit" onClick={onClose} title="Close (M or Esc)">×</button>}
    </div></div>
    <div className="navcv"><canvas ref={cv} />
      <span className="simtag">front {feed.fps('lidar_f').toFixed(0)} Hz · back {feed.fps('lidar_b').toFixed(0)} Hz · {pts} pts{self.some(v => v == null) ? ' · own body NOT filtered (no joints)' : ''}{o ? ` · odom x ${o.x.toFixed(2)} y ${o.y.toFixed(2)}` : ''}</span></div>
    <div className="navinfo">{c ? <>clearance m · ahead {fmt(c.front)} · behind {fmt(c.back)} · left {fmt(c.left)} · right {fmt(c.right)}</> : 'clearance –'}</div>
    <div className="drive"><span className="lbl">step</span>
      <Seg value={String(step)} onChange={v => setStep(+v)} title="What one press of the drive pad moves. The base overshoots ~4-6 cm and ignores < 1 cm (11-28)" options={STEPS.map(x => [String(x), `${Math.round(x * 100)} cm`] as [string, string])} />
      <HoldBtn className="dgo" blocked={!target || (blk == null ? sbk : blk) || driving} recheck={() => !target || driveBlock() || stationBlock(target)} cmd={() => stationCmd(target!)}
        title={target ? 'Hold 1 s: drive to the selected station (translation, then the turn; at most 2 m)' : 'Click a station below first'}>
        {st ? `go to ${target}` + (o ? ` · ${Math.hypot(st.x - o.x, st.y - o.y).toFixed(2)} m` : '') : 'go to station'}</HoldBtn>
      {target && (blk || sbk) && <span className="hint bad">{blk || sbk}</span>}
    </div>
    <div className="stns"><span className="lbl">stations</span>
      {Object.entries(stations).map(([n, s]) => {
        const stale = s.boot && boot && s.boot !== boot, d = o && !stale ? ` ${Math.hypot(s.x - o.x, s.y - o.y).toFixed(2)} m` : ''
        return <span key={n} className={'stn' + (stale ? ' stale' : o ? ' pick' : '') + (n === target ? ' sel' : '')}
          title={stale ? 'Saved before the robot last restarted: odometry started again from zero, so this spot is lost' : `${o ? 'Click to select, then hold go. ' : ''}odometry x ${s.x} y ${s.y}, saved ${s.saved}`}
          onClick={() => { if (!stale && o) setTarget(target === n ? null : n) }}>{n}{d}
          <button className="x" aria-label={'Delete ' + n} title="Delete" onClick={e => { e.stopPropagation(); if (target === n) setTarget(null); send({ cmd: 'station_delete', name: n }) }}>×</button></span>
      })}
      {o ? <input placeholder="+ save here" maxLength={40} spellCheck={false} value={name} aria-label="Save a station here" onChange={e => setName(e.target.value)}
        onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') saveStation() }} /> : <span className="hint">Odometry on to see and save stations</span>}
    </div>
  </section>
}
