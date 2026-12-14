/* GET a JSON route: once, or as a hook that reads it again on a timer and keeps the last good answer on screen. */
import { useCallback, useEffect, useRef, useState } from 'react'

export async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status} ${(await r.text().catch(() => '')).slice(0, 200) || r.statusText}`)
  return r.json() as Promise<T>
}

export interface Loaded<T> { data: T | null; err: string | null; loading: boolean; reload: () => void }
/** GET `url` as JSON; again every `pollMs` (0 / none: once), and on reload(). A null url loads nothing. The last good
 *  answer stays on screen while the next one loads or fails (the error is shown beside it). */
export function useJson<T>(url: string | null, pollMs = 0): Loaded<T> {
  const [st, setSt] = useState<{ url: string | null; data: T | null; err: string | null; loading: boolean }>({ url, data: null, err: null, loading: !!url })
  const seq = useRef(0)
  const load = useCallback(() => {
    if (!url) { setSt({ url, data: null, err: null, loading: false }); return }
    const mine = ++seq.current
    setSt(s => ({ url, data: s.url === url ? s.data : null, err: null, loading: true }))
    getJson<T>(url).then(
      data => { if (mine === seq.current) setSt({ url, data, err: null, loading: false }) },
      e => { if (mine === seq.current) setSt(s => ({ ...s, err: String(e.message || e), loading: false })) })
  }, [url])
  useEffect(() => {
    load()
    if (!url || !pollMs) return
    const t = setInterval(load, pollMs)
    return () => clearInterval(t)
  }, [load, url, pollMs])
  return { data: st.url === url ? st.data : null, err: st.err, loading: st.loading, reload: load }
}
