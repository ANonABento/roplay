import { useState } from 'react'
import { cancelDrive, driveHeld, holdDrive } from '../lib/drive'
import type { send } from '../lib/link'

/** A hold-to-drive button: nothing is sent unless it is held 1 s; `recheck` is asked again at the press. */
export function HoldBtn({ cmd, blocked, recheck, title, className, children }: { cmd: () => Parameters<typeof send>[0]; blocked: string | null | boolean; recheck: () => unknown; title: string; className?: string; children: React.ReactNode }) {
  const [holding, setHolding] = useState(false)
  return <button className={'dbtn hit ' + (className || '') + (holding ? ' holding' : '')} disabled={!!blocked} title={title + (typeof blocked === 'string' && blocked ? ' — ' + blocked : '')}
    onPointerDown={e => {
      if (e.button || blocked || driveHeld() || recheck()) return  // checked again at the press, not only at the last redraw
      e.currentTarget.setPointerCapture?.(e.pointerId)
      holdDrive(cmd(), setHolding)
    }}
    onPointerUp={cancelDrive} onPointerCancel={cancelDrive} onPointerLeave={cancelDrive}>{children}</button>
}
