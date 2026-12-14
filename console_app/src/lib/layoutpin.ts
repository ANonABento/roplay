/* The Live layout the operator pinned (M8): in the store, kept per laptop (prefs), read back through validPin so a
   stored value from an older page never breaks Live. */
import { get, prefs, set } from './store'
import { PIN_KEY, validPin, type LayoutId } from './layouts'

/** Pin a layout ('auto', or an id no layout has: the task sets it again). */
export function pinLayout(id: string) {
  const pin = validPin(id)
  set({ layoutPin: pin })
  prefs.set(PIN_KEY, pin)
}
export const pinNow = (): LayoutId | null => validPin(get().layoutPin)
