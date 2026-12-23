/* Shared by the v2 and next apps: after our own Start session, to Operate (Live) once the session is live -- after GO,
   not while it starts (M5: the Session page shows Starting's steps, a failure and its retry, and Ready); after END
   SESSION, back to the Session page (Setup). */
import { useEffect } from 'react'
import { go, useStore } from './store'
import { navAfter, setNavAfter } from './safety'

export function useSessionNav() {
  useEffect(() => {
    let was = useStore.getState().session.live, wasState = useStore.getState().session.state
    return useStore.subscribe(s => {
      const m = s.session
      if (m.state === 'live' && wasState !== 'live' && navAfter === 'Operate') { setNavAfter(null); go('Operate') }
      if (!m.live && !m.busy && was && navAfter === 'Setup') { setNavAfter(null); go('Setup') }
      was = m.live
      wasState = m.state
    })
  }, [])
}
