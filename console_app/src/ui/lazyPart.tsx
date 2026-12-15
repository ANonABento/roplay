/* A component whose code loads when it is first drawn (its own chunk; r3 speed: three.js stays out of the first load).
   Not React.lazy: on a page opened straight from its link, lazy's Suspense retry never committed while the gate and
   health messages kept updating the store (headless Chrome, M5 check). A plain state update when the chunk arrives
   always renders. `fallback` shows until then. */
import { useEffect, useState, type ComponentType, type ReactElement } from 'react'

export function lazyPart<P extends object>(load: () => Promise<Record<string, unknown>>, name: string,
  fallback: ReactElement | null): ComponentType<P> & { prefetch: () => Promise<unknown> } {
  let Loaded: ComponentType<P> | null = null
  let pending: Promise<unknown> | null = null
  const fetchIt = () => pending ??= load().then(m => { Loaded = m[name] as ComponentType<P> })
  function Part(props: P) {
    const [, loaded] = useState(0)
    useEffect(() => { if (!Loaded) fetchIt().then(() => loaded(n => n + 1)) }, [])
    return Loaded ? <Loaded {...props} /> : fallback
  }
  Part.prefetch = fetchIt
  return Part
}
