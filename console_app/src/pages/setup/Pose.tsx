/* Start pose: the saved arm poses. START checks the arms are at the start pose; RESET drives them
   there. Saving reads the arm joints (a ~3 s GDK process); nothing moves. The 3D view shows the
   picked pose as a ghost over the arms as they are now. */
import { Fragment, useEffect, useRef, useState } from 'react'
import { send } from '../../lib/link'
import { robotView } from '../../lib/robot3d'
import { useStore } from '../../lib/store'
import { AT_TOL, jname, poseOff } from '../../lib/status'
import { feed } from '../../lib/feed'

function diffs(j: Record<string, number> | undefined) {
  const a = feed.armsNow()
  if (!a || !j) return null
  return Object.entries(j).filter(([n]) => n in a).map(([n, q]) => [n, Math.abs(a[n] - q), a[n], q] as [string, number, number, number]).sort((x, y) => y[1] - x[1])
}

export function Pose() {
  const s = useStore(), S = s.setup.settings || {}, P = (s.setup.poses || {}) as Record<string, { joints: Record<string, number>; saved?: string }>
  const names = Object.keys(P), busy = !!s.session.homing
  const [pv, setPv] = useState<string | null>(null)
  const [del, setDel] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [hint, setHint] = useState<string | null>(null)
  const shown = pv && P[pv] ? pv : P[S.start_pose] ? S.start_pose : names[0] || null
  const host = useRef<HTMLDivElement>(null)
  useEffect(() => { robotView.load(s.model) }, [s.model])
  useEffect(() => {
    robotView.mount(host.current)
    return () => { robotView.mount(null); robotView.setGhostPose(useStore.getState().startJoints); robotView.setGhost(false) }
  }, [])
  useEffect(() => { const j = shown ? P[shown].joints : null; robotView.setGhostPose(j); robotView.setGhost(!!j) }, [shown, JSON.stringify(shown && P[shown])])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!del) return; const t = setTimeout(() => setDel(null), 3000); return () => clearTimeout(t) }, [del])
  const save = () => {
    const n = name.trim().toLowerCase()
    if (!/^[a-z0-9_]{1,40}$/.test(n)) { setHint('A name is a-z, 0-9 and _'); return }
    send({ cmd: 'pose_save', name: n }); setName(''); setHint(null)
  }
  const d = shown ? diffs(P[shown].joints) : null
  return (
    <section className="pane" id="set-start_pose">
      <div className="ph"><h2>Start pose</h2><div className="tools"><span className="hint">START checks the arms are at it · RESET drives them there · click a pose to see it</span></div></div>
      <div className="posecols">
        <div className="poselist">
          <div className="stbody">{names.length ? names.map(n => {
            const w = poseOff(P[n].joints), on = n === S.start_pose
            return <div key={n} className={'opt' + (on ? ' on' : '') + (n === shown ? ' pv' : '')} onClick={() => setPv(n)}>
              <span>{on ? '★' : ''}</span><b>{n}</b>
              <span className="r">{on ? <button className="btn" disabled>start pose</button> : <>
                <button className="btn hit" disabled={busy} onClick={e => { e.stopPropagation(); send({ cmd: 'set', key: 'start_pose', value: n }) }}>Make start pose</button>
                <button className="btn hit" onClick={e => { e.stopPropagation(); if (del === n) { setDel(null); send({ cmd: 'pose_delete', name: n }) } else setDel(n) }}>{del === n ? 'Delete: sure?' : 'Delete'}</button></>}</span>
              <em>saved {P[n].saved || '?'} · {Object.keys(P[n].joints || {}).length} joints · {w == null ? 'arms: no reading' : w[1] < AT_TOL ? 'arms are at it' : `arms ${(w[1] * 1000).toFixed(0)} mrad off (${jname(w[0])})`}</em>
            </div>
          }) : <div className="hint" style={{ padding: '12px 24px' }}>No pose saved yet: START stays locked and RESET refuses until one is. Put the arms where they should start (right after power-on they are at AgiBot's rest pose) and save it as default.</div>}</div>
          <div className="stform">
            <input type="text" value={name} placeholder="name, e.g. counter" maxLength={40} spellCheck={false} aria-label="Pose name"
              onChange={e => setName(e.target.value)} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Enter') save() }} />
            <button className="btn hit" disabled={busy} onClick={save}>Save the arms now</button>
          </div>
          <div className="hint" style={{ padding: '0 24px 12px' }}>{hint || (s.session.homing === 'saving a pose' ? 'Saving…' : busy ? `Busy: ${s.session.homing}` : 'Reads the arm joints (a ~3 s GDK process); nothing moves. Arms only.')}</div>
        </div>
        <div className="posev">
          <div className="pv3d" ref={host}><span className="simtag">{shown ? `ghost: '${shown}' · solid: the arms now` : 'no pose'}</span></div>
          <div className="offs">{!shown ? null : !d ? <span className="h">no joint reading: robot data off?</span> : <>
            <span className="h">furthest off '{shown}'</span><span className="h">now → pose</span><span className="h">off</span>
            {d.slice(0, 5).map(([n, e, a, q]) => <Fragment key={n}><span>{jname(n)}</span><span>{a.toFixed(2)} → {q.toFixed(2)}</span><span className={e < AT_TOL ? 'ok' : 'bad'}>{(e * 1000).toFixed(0)} mrad</span></Fragment>)}</>}</div>
        </div>
      </div>
    </section>
  )
}
