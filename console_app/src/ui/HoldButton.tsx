/* A press-and-hold button for a command that changes the robot without moving it (the guided Clear fault, contact
   detection on / off): nothing is sent unless it is held `ms`; letting go, leaving it or losing the pointer cancels.
   `blocked` (a reason) disables it and says why; the robot checks again whatever the page shows. */
import { useEffect, useRef, useState } from 'react'

export const HOLD_MS = 1000

export function HoldButton({ onFire, blocked, title, className, ms = HOLD_MS, children, ...rest }:
  { onFire: () => void; blocked?: string | null; title: string; className?: string; ms?: number; children: React.ReactNode; [k: `data-${string}`]: string }) {
  const [holding, setHolding] = useState(false)
  const t = useRef<ReturnType<typeof setTimeout> | null>(null)
  const cancel = () => { if (t.current) clearTimeout(t.current); t.current = null; setHolding(false) }
  useEffect(() => cancel, [])
  useEffect(() => { if (blocked) cancel() }, [blocked])
  return <button {...rest} className={'cx-hold hit ' + (className || '') + (holding ? ' holding' : '')} aria-disabled={!!blocked}
    title={title + (blocked ? ' — ' + blocked : ` (hold ${ms / 1000} s)`)} style={{ ['--cx-hold-ms' as string]: ms + 'ms' }}
    onPointerDown={e => {
      if (e.button || blocked || t.current) return
      e.currentTarget.setPointerCapture?.(e.pointerId)
      setHolding(true)
      t.current = setTimeout(() => { t.current = null; setHolding(false); onFire() }, ms)
    }}
    onPointerUp={cancel} onPointerCancel={cancel} onPointerLeave={cancel} onContextMenu={e => e.preventDefault()}>
    <span className="cx-hold-fill" /><span className="cx-hold-t">{children}</span></button>
}
