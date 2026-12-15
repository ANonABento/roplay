import { createRoot } from 'react-dom/client'
import './ui/base.css'
import './world/world.css'
import './app.css'
import './lib/link'     // the safety link (heartbeat, dead-man) starts at once, before anything draws
import './lib/awake'    // a Web Lock: Chrome doesn't freeze (or discard) a tab that holds one; a frozen tab stops the heartbeat
import './lib/feed'     // the one robot-data socket
import './lib/nav'      // LiDAR points into base_link (the minimap, the drive pad's checks, the LiDAR layer)
import { App } from './App'

import { feed } from './lib/feed'
import { get3 } from './world/store3'
import { robotView } from './lib/robot3d'
import { world3 } from './world/world3d'
import { LIVE } from './world/livestate'
import { NAV } from './lib/nav'

document.body.classList.add('v3', 'next')
// for checks from a script: what the page has decoded and drawn (read-only)
;(window as unknown as { __next: unknown }).__next = () => {
  const s = get3(), d = feed.cams.depth.depth
  return { screen: s.screen, worldUp: s.worldUp, look: s.look?.stamp ?? null, lookLabels: s.lookData?.labels ? [s.lookData.labels.w, s.lookData.labels.h] : null,
    liveDepth: d ? [d.w, d.h] : null, model: !!robotView.model, traj: !!s.traj, pick: s.world?.pick?.name ?? null, rig: !!s.rig, drawn: world3.counts(),
    live: { look: LIVE.look, items: LIVE.items.map(x => [x.name, x.check.status, x.colour.hull.length]), headMoved: LIVE.headMoved },
    want: (feed as unknown as { sent: string }).sent, lidarAgeMs: Object.fromEntries(Object.entries(NAV.at).map(([k, t]) => [k, Math.round(performance.now() - t)])), lidarPts: Object.values(NAV.pts).reduce((n, a) => n + a.length / 3, 0) }
}
createRoot(document.getElementById('root')!).render(<App />)
