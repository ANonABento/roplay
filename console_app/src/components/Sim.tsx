import { useEffect, useRef, useState } from 'react'
import { feed } from '../feed'
import { robotView } from '../robot3d'
import { prefs, toggleOdom, useStore } from '../store'
import { PlanView } from './PlanView'
import { useTick, useWant } from './util'
import { Pane } from './util'

export function Sim() {
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model), startJoints = useStore(s => s.startJoints), homing = useStore(s => s.session.homing)
  const robot = useStore(s => s.health.robot) || {}
  const odom = useStore(s => s.odom)
  const [follow, setFollow] = useState(true)
  const [plan, setPlan] = useState<boolean>(() => prefs.get('simPlan', false))
  useTick(1000)
  useWant(() => ({ hz: 30, odom }), [odom])
  useEffect(() => { robotView.load(model) }, [model])
  useEffect(() => { robotView.mount(host.current); return () => robotView.mount(null) }, [])
  // while RESET drives the arms, the start pose they are driving to shows as a ghost
  const ghost = /^driving/.test(homing || '')
  useEffect(() => { if (!plan) { robotView.setGhostPose(startJoints); robotView.setGhost(ghost) } }, [startJoints, ghost, plan])
  useEffect(() => { robotView.follow = follow }, [follow])

  const st = robotView.status()
  const k = st === 'wait' && robot.feed && robot.feed !== 'running' ? 'feed' : st
  const notice = k ? {
    title: { model: 'Loading the robot model…', failed: 'Robot model failed to load', feed: 'Robot data ' + (robot.feed || 'off'), wait: 'Waiting for joint states…', stale: 'No joint states for 3 s' }[k],
    text: k === 'failed' ? robotView.failed! : k === 'feed' ? robot.why || '' : "Motion and safety don't depend on this view.",
    kind: k === 'failed' ? 'err' as const : undefined,
  } : null
  const m = robotView.model
  return (
    <Pane id="p-sim" title="3D Sim" notice={notice} tools={<>
      <button className={'tg hit' + (odom ? ' on' : '')} onClick={() => toggleOdom()}
        title="Base position and trail from odometry. Off by default: reading it costs the robot ~5 % of a core (TF), and the base mostly stands still">Odometry</button>
      <button className={'tg hit' + (plan ? ' on' : '')} onClick={() => { setPlan(!plan); prefs.set('simPlan', !plan) }}
        title="Plan view: the eyes' latest look (table, bin, items; its marked.png is in Cameras, Eyes) and the pick_place run from it, replayed as a ghost arm over the live robot">Plan view</button>
      <button className={'tg hit' + (follow ? ' on' : '')} onClick={() => setFollow(!follow)} title="Keep the camera on the robot">Follow</button>
      <button className="tg hit" onClick={() => robotView.home()} title="Back to the default view">View</button>
    </>}>
      <div className="pbody sim" ref={host}>
        {m && <span className={'simtag' + (plan ? ' up' : '')}>{m.robot} · {feed.q ? 'live' : '—'}{plan ? ' · ghost: plan' : ghost ? ' · ghost: start pose' : ''}</span>}
        <PlanView on={plan} />
      </div>
    </Pane>
  )
}
