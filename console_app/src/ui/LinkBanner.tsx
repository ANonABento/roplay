/* The link banner (console r3 item 4), a row of the chrome shown only when there is something to say: the console is
   gone (how long, what to check) or restarting (it said so), it came back after a restart, or this page is from before a
   deploy (Reload, and a reload by itself when nothing moves: version.ts mayReload). The safety link reconnects by itself
   (link.ts); this only says what is happening. Redraws at most BANNER_HZ while it shows. */
import { useEffect, useRef, useState } from 'react'
import { get, useStore } from '../lib/store'
import { BUNDLE, bannerOf, mayReload, RELOAD_IN_S, TRIED_KEY } from '../lib/version'

const BANNER_HZ = 4
const typing = () => !!(document.activeElement as HTMLElement | null)?.closest?.('input,textarea,select,[contenteditable=true]')
const at = (t: number) => new Date(t).toTimeString().slice(0, 8)
const tried = (bundle: string | null | undefined) => { try { return !!bundle && sessionStorage.getItem(TRIED_KEY) === bundle } catch { return false } }
function reloadFor(bundle: string | null | undefined) {
  try { if (bundle) sessionStorage.setItem(TRIED_KEY, bundle) } catch { /* private mode: reload anyway */ }
  location.reload()
}

export function LinkBanner() {
  const lost = useStore(s => s.lost), server = useStore(s => s.server), bye = useStore(s => s.bye)
  const [, tick] = useState(0)
  const lostSince = useRef<number | null>(null)
  const boot = useRef<number | null>(null)
  const helloAt = useRef<number | null>(null)
  const [restartedAt, setRestartedAt] = useState<number | null>(null)
  const [left, setLeft] = useState(RELOAD_IN_S)
  if (lost && lostSince.current == null) lostSince.current = Date.now()
  if (!lost) lostSince.current = null
  useEffect(() => {  // a new boot after the first: the console restarted (and this page reconnected by itself)
    if (!server) return
    helloAt.current = Date.now()  // (a hello: the server object is new on each)
    if (boot.current != null && server.boot !== boot.current) setRestartedAt(Date.now())
    boot.current = server.boot
  }, [server])
  const now = Date.now()
  const b = bannerOf({ lost, lostFor: lostSince.current == null ? 0 : now - lostSince.current, helloAt: helloAt.current, bye, now, server, mine: BUNDLE, restartedAt })
  const active = lost || b.kind !== 'none'
  useEffect(() => {
    if (!active) return
    const t = setInterval(() => tick(n => n + 1), 1000 / BANNER_HZ)
    return () => clearInterval(t)
  }, [active])
  const s = get()
  const q = mayReload({ gate: s.gate, lost, holding: Object.values(s.holding).some(Boolean), typing: typing(), palette: s.palette, homing: !!s.session.homing, tried: tried(server?.bundle) })
  useEffect(() => {  // a page from before a deploy: count down while it may reload, then reload (the place is in the address)
    if (b.kind !== 'version') { setLeft(RELOAD_IN_S); return }
    const t = setInterval(() => {
      const s2 = get()
      const ok = mayReload({ gate: s2.gate, lost: s2.lost, holding: Object.values(s2.holding).some(Boolean), typing: typing(), palette: s2.palette, homing: !!s2.session.homing, tried: tried(s2.server?.bundle) }).ok
      setLeft(l => { if (!ok) return RELOAD_IN_S; if (l <= 1) reloadFor(s2.server?.bundle); return l - 1 })
    }, 1000)
    return () => clearInterval(t)
  }, [b.kind])
  if (b.kind === 'none') return null
  if (b.kind === 'lost') return <div className="cx-banner l-bad" role="alert" data-banner="lost" data-restarting={b.restarting ? 1 : 0}>
    {b.restarting
      ? <><b>The console is restarting</b> (it said so at {at(bye!.at)}) · reconnecting by itself · {b.secs} s</>
      : <><b>No answer from the console for {b.secs} s</b> · reconnecting every second · this page keeps its place</>}
    <span className="cx-bfix">If something was moving, the robot stopped itself (the dead-man). {b.restarting ? 'A restart takes a few seconds.' : 'If it stays: scripts/console.sh status (the ssh tunnel), then scripts/console.sh (restarts the console on the Thor).'}</span>
  </div>
  if (b.kind === 'restarted') return <div className="cx-banner l-ok" role="status" data-banner="restarted">
    <b>The console restarted</b> · reconnected at {at(b.at)}; this page kept its place (events since are in Activity)
  </div>
  return <div className="cx-banner l-warn" role="alert" data-banner="version" data-left={q.ok ? left : ''}>
    <b>A new console version is on the robot</b> (a deploy): this page is from before it.
    <button className="cx-btn" data-act="reload" onClick={() => reloadFor(null)}>Reload now</button>
    <span className="cx-bfix">{q.ok ? `Reloading by itself in ${left} s; you stay on this page.` : `Reloads by itself when it can: it ${q.why}.`}</span>
  </div>
}
