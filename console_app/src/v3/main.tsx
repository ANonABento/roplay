import { createRoot } from 'react-dom/client'
import '../styles.css'
import './v3.css'
import '../link'     // the safety link (heartbeat, dead-man) starts at once, as on v2
import '../feed'
import '../nav'     // LiDAR points into base_link (the LiDAR layer)
import { App3 } from './App3'

import { feed } from '../feed'
import { get3 } from './store3'
import { robotView } from '../robot3d'
import { world3 } from './world3d'

document.body.classList.add('v3')
// for scripts/console_v3_shots.py: what the page has decoded (read-only)
;(window as unknown as { __v3: unknown }).__v3 = () => {
  const s = get3(), d = feed.cams.depth.depth
  return { worldUp: s.worldUp, look: s.look?.stamp ?? null, lookDepth: s.lookData?.depth ? [s.lookData.depth.w, s.lookData.depth.h] : null,
    lookLabels: s.lookData?.labels ? [s.lookData.labels.w, s.lookData.labels.h] : null, liveDepth: d ? [d.w, d.h, d.data.filter(v => v > 0).length] : null,
    model: !!robotView.model, traj: !!s.traj, pick: s.world?.pick?.name ?? null, rig: !!s.rig, drawn: world3.counts() }
}
createRoot(document.getElementById('root')!).render(<App3 />)
