/* Keep Chrome from freezing this tab (console r3 12-14 item 1). A frozen page freezes its Worker too, and the dead-man
   heartbeat (link.ts) stops: measured with scripts/console_hb_probe.py, a 1 s freeze is a 1.3 s gap at the gate (the
   0.5 s dead-man stops a run; the heartbeat helper covers up to 3 s). Chrome freezes hidden tabs under Energy Saver and
   discards them under Memory Saver, but not a page that holds a Web Lock: so the page holds one, for as long as it is
   open. Nothing else: the lock guards nothing, and each page has its own name (two console tabs never wait on each
   other). Hiding the tab, minimising the window or a busy main thread never paused the worker (the same probe). */
const NAME = 'roplay-console-awake-'

export function holdAwake(): boolean {
  const locks = (navigator as Navigator & { locks?: LockManager }).locks
  if (!locks?.request) return false
  locks.request(NAME + Math.random().toString(36).slice(2), () => new Promise<never>(() => {})).catch(() => {})
  return true
}
holdAwake()
