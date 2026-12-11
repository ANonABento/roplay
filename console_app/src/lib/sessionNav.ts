/* Shared by the v2 and next apps: after our own Go live, to Operate once the session is up; after END SESSION, back
   to Setup. */
import { useEffect } from 'react'
import { go, useStore } from './store'
import { navAfter, setNavAfter } from './safety'

export function useSessionNav() {
  useEffect(() => {
    let was = useStore.getState().session.live
    return useStore.subscribe(s => {
      const m = s.session
      if (m.live && !was && navAfter === 'Operate') { setNavAfter(null); go('Operate') }
      if (!m.live && !m.busy && was && navAfter === 'Setup') { setNavAfter(null); go('Setup') }
      was = m.live
    })
  }, [])
}
