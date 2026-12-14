/* Runs' 3-D replay (M9; user Q31: our own three.js world, no Rerun): the console's one renderer (lib/robot3d.ts
   robotView, as the Skills bench uses it), solo while Runs is open: the robot posed from the run's trajectory at the
   cursor (setStill; the live joint feed is left alone), the run's scene (table, bin, items) and the flange's path --
   the posed trajectory's and, after a real run, the plan's beside it. The page's other views get the renderer back on
   close. Drawn on the laptop only; the Thor served two files. */
import { useEffect, useRef } from 'react'
import { useStore } from '../../lib/store'
import { robotView, sceneLayer, type RunScene } from '../../lib/robot3d'
import { jointsAt, span, type Traj } from '../../lib/planview'
import type { replayOf } from '../../lib/timeline'
import type { Cursor } from './Runs'

const LAYER = 'runs_scene', PATH_POSE = 'runs_path', PATH_PLAN = 'runs_plan'
const POSE_PATH = 0xe6e8eb, PLAN_PATH = 0x767d86  // ink and grey (ISA-101: no state colour for "the plan")
const PATH_STEP_S = 0.25, PATH_MAX = 200

function flangeOf(tr: Traj): string { return tr.names.some(n => n.includes('arm_l_')) && !tr.names.some(n => n.includes('arm_r_')) ? 'arm_l_end_link' : 'arm_r_end_link' }
function path(tr: Traj): number[][] {
  const [a, b] = span(tr), n = Math.min(PATH_MAX, Math.max(2, Math.round((b - a) / PATH_STEP_S)))
  const samples: Record<string, number>[] = []
  for (let i = 0; i <= n; i++) samples.push(jointsAt(tr, a + (b - a) * i / n))
  return robotView.linkPath(samples, flangeOf(tr))
}

export function Replay({ rp, scene, cursor }: { rp: ReturnType<typeof replayOf>; scene: Record<string, any> | null; cursor: Cursor }) {
  const host = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model)
  useEffect(() => {
    if (!host.current) return
    robotView.mount(host.current); robotView.theme(true); robotView.setRobotVisible(true)
    robotView.solo([LAYER, PATH_POSE, PATH_PLAN])
    return () => {
      robotView.setStill(null); robotView.addLayer(LAYER, null); robotView.setPath(PATH_POSE, null); robotView.setPath(PATH_PLAN, null)
      robotView.solo(null); robotView.mount(null)
    }
  }, [])
  useEffect(() => { robotView.addLayer(LAYER, scene ? sceneLayer(scene as RunScene) : null) }, [scene])
  useEffect(() => {
    let live = true
    const draw = () => {
      if (!live || !robotView.model) return
      const pp = rp.pose ? path(rp.pose) : null, pl = rp.plan ? path(rp.plan) : null
      robotView.setPath(PATH_POSE, pp, POSE_PATH)
      robotView.setPath(PATH_PLAN, pl, PLAN_PATH)
      if (host.current) host.current.dataset.path = String(pp?.length || 0)  // (for the UI check: the flange's path is drawn)
      robotView.viewFrom('work')
      if (rp.pose) robotView.setStill(jointsAt(rp.pose, rp.offset + cursor.t))
    }
    if (model) robotView.load(model).then(draw)
    return () => { live = false }
  }, [model, rp, cursor])
  useEffect(() => cursor.sub(t => { if (rp.pose && robotView.model) robotView.setStill(jointsAt(rp.pose, rp.offset + t)) }), [cursor, rp])
  return <div className="rn-view" ref={host} />
}
