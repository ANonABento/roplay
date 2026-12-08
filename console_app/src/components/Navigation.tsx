/* Navigation pane: obstacles from above (+x ahead = up), clearance per side, stations, and the drive
   bar. Each move is a fresh 1 s hold; a release anywhere cancels it. */
import { useEffect, useRef, useState } from 'react'
import { send } from '../link'
import { robotView } from '../robot3d'
import { feed } from '../feed'
import { prefs, toggleOdom, useStore } from '../store'
import { clearance, DIRS, driveBlock, FLOOR_Z, LIDQ, NAV, odomPose, recentDrive, stationBlock, stepBlock, toBase, TOP_Z, lidarFresh } from '../nav'
import { Pane, Seg, useTick, useWant } from './util'

type Q = keyof typeof LIDQ
const hcol = (z: number) => { const t = Math.max(0, Math.min(1, (z - FLOOR_Z) / (TOP_Z - FLOOR_Z))); return `hsl(${200 - t * 200},80%,${45 + t * 5}%)` }

function draw(cv: HTMLCanvasElement, range: number, stations: Record<string, any>, boot: string | undefined) {
  const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr)
  if (!W || !H) return
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H }
  const g = cv.getContext('2d')!, cx = W / 2, cy = H / 2, s = Math.min(W, H) / 2 / range, css = getComputedStyle(document.documentElement)
  const P = (x: number, y: number): [number, number] => [cx - y * s, cy - x * s]  // base_link: +x ahead = up, +y left = left
  g.clearRect(0, 0, W, H); g.lineWidth = dpr; g.font = `${11 * dpr}px JetBrains Mono, monospace`
  g.strokeStyle = css.getPropertyValue('--line'); g.fillStyle = css.getPropertyValue('--faint')
  for (let r = 1; r <= range; r += range > 6 ? 2 : 1) { g.beginPath(); g.arc(cx, cy, r * s, 0, 7); g.stroke(); g.fillText(r + ' m', cx + 3 * dpr, cy - r * s - 3 * dpr) }
  const o = odomPose()
  if (o) {
    const tr = NAV.trail, l = tr[tr.length - 1]
    if (!l || Math.hypot(l[0] - o.x, l[1] - o.y) > 0.02) { tr.push([o.x, o.y]); if (tr.length > 2000) tr.shift() }
    g.strokeStyle = css.getPropertyValue('--mute'); g.beginPath()
    tr.forEach(([x, y], i) => { const [a, b] = P(...toBase(o, x, y)); if (i) g.lineTo(a, b); else g.moveTo(a, b) }); g.stroke()
    for (const [n, st] of Object.entries(stations)) {
      if (st.boot && boot && st.boot !== boot) continue
      const [bx, by] = toBase(o, st.x, st.y), [a, b] = P(bx, by), h = st.yaw - o.yaw
      g.fillStyle = g.strokeStyle = '#7c3aed'
      g.beginPath(); g.arc(a, b, 5 * dpr, 0, 7); g.fill(); g.beginPath(); g.moveTo(a, b); g.lineTo(a - Math.sin(h) * 14 * dpr, b - Math.cos(h) * 14 * dpr); g.stroke(); g.fillText(n, a + 7 * dpr, b - 7 * dpr)
    }
  }
  const fresh = performance.now() - 3000
  for (const [cam, a] of Object.entries(NAV.pts)) {
    if (NAV.at[cam] < fresh) continue
    for (let i = 0; i < a.length; i += 3) { const [px, py] = P(a[i], a[i + 1]); if (px < 0 || py < 0 || px > W || py > H) continue; g.fillStyle = hcol(a[i + 2]); g.fillRect(px - dpr, py - dpr, 2 * dpr, 2 * dpr) }
  }
  const f = NAV.foot || [-.38, .38, -.32, .32], [x0, y0] = P(f[1], f[3]), [x1, y1] = P(f[0], f[2])
  g.fillStyle = css.getPropertyValue('--sub'); g.strokeStyle = css.getPropertyValue('--ink'); g.fillRect(x0, y0, x1 - x0, y1 - y0); g.strokeRect(x0, y0, x1 - x0, y1 - y0)
  g.beginPath(); g.moveTo(cx, y0 + 4 * dpr); g.lineTo(cx - 6 * dpr, y0 + 14 * dpr); g.lineTo(cx + 6 * dpr, y0 + 14 * dpr); g.closePath(); g.fillStyle = css.getPropertyValue('--ink'); g.fill()
}

/* a drive hold: one at a time, cancelled by a release anywhere, a blur, or the tab going hidden */
let dHold: { t: number; set: (b: boolean) => void } | null = null
function cancelDrive() { if (!dHold) return; clearTimeout(dHold.t); dHold.set(false); dHold = null }
addEventListener('pointerup', cancelDrive); addEventListener('blur', cancelDrive); document.addEventListener('visibilitychange', cancelDrive)

function HoldBtn({ cmd, blocked, recheck, title, className, children }: { cmd: () => any; blocked: string | null | boolean; recheck: () => unknown; title: string; className?: string; children: React.ReactNode }) {
  const [holding, setHolding] = useState(false)
  return <button className={'dbtn hit ' + (className || '') + (holding ? ' holding' : '')} disabled={!!blocked} title={title + (typeof blocked === 'string' && blocked ? ' — ' + blocked : '')}
    onPointerDown={e => {
      if (e.button || blocked || dHold || recheck()) return  // checked again at the press, not only at the last redraw
      e.currentTarget.setPointerCapture?.(e.pointerId); setHolding(true)
      const c = cmd()
      dHold = { set: setHolding, t: window.setTimeout(() => { setHolding(false); dHold = null; send(c) }, 1000) }
    }}
    onPointerUp={cancelDrive} onPointerCancel={cancelDrive} onPointerLeave={cancelDrive}>{children}</button>
}

/** `rate`: a fixed LiDAR rate (the next console: rates are set on the server, no Low / Std / High). */
export function Navigation({ rate }: { rate?: { hz: number; stride: number } } = {}) {
  const s = useStore(), cv = useRef<HTMLCanvasElement>(null)
  const [q, setQ] = useState<Q>(() => prefs.get('lidq', 'std'))
  const [range, setRange] = useState<number>(() => +prefs.get('navr', 6))
  const [step, setStep] = useState<number>(() => +prefs.get('dstep', 0.1))
  const [target, setTarget] = useState<string | null>(null)
  const [name, setName] = useState('')
  useTick(300)
  useWant(() => ({ lidar: rate || LIDQ[q], odom: s.odom, hz: 5 }), [q, s.odom, rate?.hz, rate?.stride])  // joints: the robot's own body is filtered out
  useEffect(() => { robotView.load(s.model) }, [s.model])
  const stations = (s.setup.stations || {}) as Record<string, any>, boot = s.setup.boot as string | undefined
  useEffect(() => {
    const el = cv.current!
    let raf = 0
    const loop = () => { raf = requestAnimationFrame(loop); if (NAV.dirty) { NAV.dirty = false; draw(el, range, stations, boot) } }
    NAV.dirty = true; loop()
    const ro = new ResizeObserver(() => { NAV.dirty = true }); ro.observe(el)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [range, JSON.stringify(stations), boot])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (target && !stations[target]) setTarget(null) }, [target, stations])

  const c = clearance(), R = s.health.robot || {}, o = odomPose()
  const fmt = (v: number) => v === Infinity ? <b>—</b> : <b className={v < 0.3 ? 'near' : v < 0.8 ? 'mid' : ''}>{v.toFixed(2)}</b>
  const fps = (k: 'lidar_f' | 'lidar_b') => feed.fps(k).toFixed(0)
  const pts = Object.values(NAV.pts).reduce((n, a) => n + a.length / 3, 0)
  const self = Object.values(NAV.self)
  const k = !R.feed ? 'wait' : R.feed !== 'running' ? R.feed : lidarFresh(3000) || Object.keys(NAV.at).length ? null : 'lidar'
  const notice = k ? { title: ({ wait: 'Waiting for the robot…', starting: 'Robot data starting…', restart: 'Robot data restarting…', down: 'Robot data down', off: 'Robot data off', lidar: 'Waiting for the LiDARs…' } as any)[k] || 'Robot data ' + k,
    text: k === 'lidar' ? 'Sweeps are sent only while this pane is on screen.' : R.why || '', kind: k === 'down' ? 'err' as const : undefined } : null

  const blk = driveBlock(), driving = s.session.homing === 'driving the base'
  const sbk = target && blk == null ? stationBlock(target) : null, st = target ? stations[target] : null
  const last = recentDrive()
  const hint = driving ? 'Driving… Space = PAUSE · the base also stops for obstacles itself' : blk ? blk : sbk ? `go to ${target}: ${sbk}`
    : last ? `last: ${last.what} — ${last.why}` : 'Hold a button 1 s to step. Watch the robot: the e-stop is the real stop.'
  const saveStation = () => { const n = name.trim().toLowerCase(), p = odomPose(); if (!/^[a-z0-9_]{1,40}$/.test(n) || !p) return; send({ cmd: 'station_save', name: n, x: p.x, y: p.y, yaw: p.yaw }); setName('') }
  return (
    <Pane id="p-nav" title="Navigation" notice={notice} tools={<>
      {!rate && <Seg value={q} onChange={v => { setQ(v); prefs.set('lidq', v) }} title="LiDAR sweeps a second / share of points sent. The robot sends every n-th point's xyz as the GDK has it; this laptop places, filters and draws them" options={[['low', 'Low'], ['std', 'Std'], ['high', 'High']]} />}
      <Seg value={String(range) as '3' | '6' | '12'} onChange={v => { setRange(+v); prefs.set('navr', +v); NAV.dirty = true }} title="Range shown" options={[['3', '3 m'], ['6', '6 m'], ['12', '12 m']]} />
      <button className={'tg hit' + (s.odom ? ' on' : '')} onClick={toggleOdom} title="Base position, trail and stations from odometry. Off by default: reading it costs the robot ~5 % of a core (TF)">Odometry</button>
    </>}>
      <div className="navcv"><canvas ref={cv} />
        <span className="simtag">front {fps('lidar_f')} Hz · back {fps('lidar_b')} Hz · {pts} pts{self.some(v => v == null) ? ' · own body NOT filtered (no joints)' : ` · ${self.reduce((a, b) => a! + b!, 0)} own`}{o ? ` · odom x ${o.x.toFixed(2)} y ${o.y.toFixed(2)}` : ''}</span></div>
      <div className="navinfo">{c ? <>clearance m · ahead {fmt(c.front)} · behind {fmt(c.back)} · left {fmt(c.left)} · right {fmt(c.right)}</> : 'clearance –'}</div>
      <div className="drive"><span className="lbl">drive</span>
        <Seg value={String(step)} onChange={v => { setStep(+v); prefs.set('dstep', +v) }} title="Step per press. The base overshoots ~4-6 cm and ignores < 1 cm (11-28)" options={[['0.05', '5 cm'], ['0.1', '10 cm'], ['0.25', '25 cm']]} />
        {([['f', '▲', 'Hold 1 s: ahead'], ['b', '▼', 'Hold 1 s: back'], ['l', '◀', 'Hold 1 s: sideways left'], ['r', '▶', 'Hold 1 s: sideways right'], ['ccw', '⟲', 'Hold 1 s: turn left 15°'], ['cw', '⟳', 'Hold 1 s: turn right 15°']] as const).map(([d, label, t]) => {
          const b = blk == null ? stepBlock(d, step) : blk, v = DIRS[d]
          return <HoldBtn key={d} className="dir" blocked={b || driving} recheck={() => driveBlock() || stepBlock(d, step)} title={t} cmd={() => ({ cmd: 'drive', dx: v[0] * step, dy: v[1] * step, dyaw: v[2] })}>{label}</HoldBtn>
        })}
        <HoldBtn className="dgo" blocked={!target || (blk == null ? sbk : blk) || driving} recheck={() => !target || driveBlock() || stationBlock(target)} cmd={() => ({ cmd: 'drive', station: target })}
          title={target ? 'Hold 1 s: drive to the selected station (translation, then the turn; at most 2 m)' : 'Click a station below first'}>
          {st ? `go to ${target}` + (o ? ` · ${Math.hypot(st.x - o.x, st.y - o.y).toFixed(2)} m` : '') : 'go to station'}</HoldBtn>
        <span className={'hint' + (driving ? ' go' : blk || sbk ? ' bad' : '')}>{hint}</span>
      </div>
      <div className="stns"><span className="lbl">stations</span>
        {Object.entries(stations).map(([n, st]) => {
          const stale = st.boot && boot && st.boot !== boot, d = o && !stale ? ` ${Math.hypot(st.x - o.x, st.y - o.y).toFixed(2)} m` : ''
          return <span key={n} className={'stn' + (stale ? ' stale' : o ? ' pick' : '') + (n === target ? ' sel' : '')}
            title={stale ? 'Saved before the robot last restarted: odometry started again from zero, so this spot is lost' : `${o ? 'Click to select, then hold go in the drive bar. ' : ''}odometry x ${st.x} y ${st.y}, saved ${st.saved}`}
            onClick={() => { if (!stale && o) setTarget(target === n ? null : n) }}>{n}{d}
            <button className="x" aria-label={'Delete ' + n} title="Delete" onClick={e => { e.stopPropagation(); if (target === n) setTarget(null); send({ cmd: 'station_delete', name: n }) }}>×</button></span>
        })}
        {o ? <input placeholder="+ save here" maxLength={40} spellCheck={false} value={name} aria-label="Save a station here" onChange={e => setName(e.target.value)}
          onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') saveStation() }} /> : <span className="hint">Odometry on to see and save stations</span>}
      </div>
    </Pane>
  )
}
