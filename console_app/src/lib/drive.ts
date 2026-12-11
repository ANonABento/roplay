/* The drive pad's live side: the step and the picked station (shared by the pad under the conversation and the map),
   and the hold. A drive hold: one at a time, sent after 1 s, cancelled by a release anywhere, a blur, or the tab going
   hidden. (Moved as it was from the Navigation pane.) */
import { create } from 'zustand'
import { send } from './link'
import { prefs } from './store'

export const useDrive = create<{ step: number; target: string | null }>(() => ({ step: +prefs.get('dstep', 0.1), target: null }))
export const setStep = (step: number) => { useDrive.setState({ step }); prefs.set('dstep', step) }
export const setTarget = (target: string | null) => useDrive.setState({ target })

let dHold: { t: number; set: (b: boolean) => void } | null = null
export function cancelDrive() { if (!dHold) return; clearTimeout(dHold.t); dHold.set(false); dHold = null }
addEventListener('pointerup', cancelDrive); addEventListener('blur', cancelDrive); document.addEventListener('visibilitychange', cancelDrive)
export const driveHeld = () => !!dHold
/** Start the 1 s hold: `cmd` is sent when the second is up, unless cancelled first. */
export function holdDrive(cmd: Parameters<typeof send>[0], set: (b: boolean) => void) {
  set(true)
  dHold = { set, t: window.setTimeout(() => { set(false); dHold = null; send(cmd) }, 1000) }
}
