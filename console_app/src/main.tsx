import { createRoot } from 'react-dom/client'
import './ui/base.css'
import './world/world.css'
import './app.css'
import './lib/link'     // the safety link (heartbeat, dead-man) starts at once, before anything draws
import './lib/awake'    // a Web Lock: Chrome doesn't freeze (or discard) a tab that holds one; a frozen tab stops the heartbeat
import './lib/feed'     // the one robot-data socket
import './lib/nav'      // LiDAR points into base_link (the minimap, the drive pad's checks, the LiDAR layer)
import { App } from './App'

document.body.classList.add('v3', 'next')
createRoot(document.getElementById('root')!).render(<App />)
