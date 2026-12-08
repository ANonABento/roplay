import { createRoot } from 'react-dom/client'
import '../styles.css'
import '../v3/v3.css'
import './next.css'
import '../link'     // the safety link (heartbeat, dead-man) starts at once, before anything draws
import '../feed'     // the one robot-data socket
import '../nav'      // LiDAR points into base_link (the LiDAR layer, the Navigation page)
import { NextApp } from './NextApp'

import { feed } from '../feed'
import { get3 } from '../v3/store3'
import { robotView } from '../robot3d'
import { world3 } from '../v3/world3d'
import { LIVE } from './livestate'

document.body.classList.add('v3', 'next')
// for scripts/console_next_shots.py: what the page has decoded and drawn (read-only)
;(window as unknown as { __next: unknown }).__next = () => {
  const s = get3(), d = feed.cams.depth.depth
  return { screen: s.screen, worldUp: s.worldUp, look: s.look?.stamp ?? null, lookLabels: s.lookData?.labels ? [s.lookData.labels.w, s.lookData.labels.h] : null,
    liveDepth: d ? [d.w, d.h] : null, model: !!robotView.model, traj: !!s.traj, pick: s.world?.pick?.name ?? null, rig: !!s.rig, drawn: world3.counts(),
    live: { look: LIVE.look, items: LIVE.items.map(x => [x.name, x.check.status, x.colour.hull.length]), headMoved: LIVE.headMoved }, replayAt: s.replayAt }
}
createRoot(document.getElementById('root')!).render(<NextApp />)
