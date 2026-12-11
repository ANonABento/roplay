/* The e-stop pedal, from the robot's power report (feed.py power(): the GDK's chassis power state,
   emergency_stop_pedal_state / emergency_stop_pedal_fault_state; -1: the field wasn't there). Pure: pedal.test.ts.
   The GDK documents no values: 0 is read as released / no fault (the robot runs with it), anything else as pressed /
   faulted, and the raw number is always shown so the operator can tell if that reading is wrong. */
import type { Level } from './store'

export function pedalItem(pw: { pedal?: number | null; pedal_fault?: number | null } | null | undefined): [string, Level, string] | null {
  if (!pw || (pw.pedal == null && pw.pedal_fault == null)) return null
  const p = pw.pedal ?? -1, f = pw.pedal_fault ?? -1
  if (f > 0) return ['E-stop pedal', 'bad', `FAULT (code ${f}): the pedal may not stop the robot · state ${p}`]
  if (p > 0) return ['E-stop pedal', 'bad', `PRESSED (state ${p})`]
  if (p < 0 || f < 0) return ['E-stop pedal', 'warn', `no reading (state ${p}, fault ${f})`]
  return ['E-stop pedal', 'ok', 'released, no fault (0 / 0)']
}
