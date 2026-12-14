/* The event spine on the page (server: roplay/runtime/g2/console/events.py). Pure functions: the store keeps the list,
   the chrome draws toasts and the Activity drawer from it. Events arrive on the safety link (/ws) as they happen; a page
   that connects gets the server's recent ones in the hello. Order is the server's seq (a command event is sent beside
   its command, so it can land after that command's refusal). */

export type EventKind = 'refusal' | 'command' | 'state' | 'owner' | 'lease' | 'fault'
export interface Fix { label: string; key?: string; cmd?: string; page?: string }
export interface Owner { kind: string; label: string }
export interface Ev {
  t: 'event'; kind: EventKind; seq: number; boot: number; at: number
  cmd?: string; why?: string | null; fix?: Fix; source?: string; by_page?: string | null; args?: Record<string, unknown>
  what?: string; was?: any; now?: any; owner?: Owner; holder?: string | null; forced?: boolean
  id?: string; text?: string; code?: number; state?: string; prio?: string  // a fault (faults.ts)
}

export const EVENTS_KEPT = 500  // on the page (the day file on the robot keeps them all)
export const BREADCRUMBS = 10  // events shown before a refusal (Sentry's breadcrumbs)
export const TOAST_MS = 8000  // a toast stays this long unless the pointer is on it
export const TOASTS_MAX = 3

const order = (a: Ev, b: Ev) => a.boot - b.boot || a.seq - b.seq

/** `list` plus `incoming`, in server order, without duplicates (a reconnect's hello repeats recent ones), at most `max`. */
export function addEvents(list: Ev[], incoming: Ev[], max = EVENTS_KEPT): Ev[] {
  if (!incoming.length) return list
  const seen = new Set(list.map(e => e.boot + ':' + e.seq))
  const fresh = incoming.filter(e => e && e.t === 'event' && !seen.has(e.boot + ':' + e.seq))
  if (!fresh.length) return list
  const out = list.concat(fresh)
  for (let i = Math.max(1, list.length); i < out.length; i++) if (order(out[i], out[i - 1]) < 0) { out.sort(order); break }
  return out.length > max ? out.slice(out.length - max) : out
}

/** The events just before `ev` (oldest first): what led up to a refusal. */
export function breadcrumbs(list: Ev[], ev: Ev, n = BREADCRUMBS): Ev[] {
  const i = list.findIndex(e => e.boot === ev.boot && e.seq === ev.seq)
  return i < 0 ? [] : list.slice(Math.max(0, i - n), i)
}

/** Does this event get a toast? Refusals (amber, with the fix), a robot fault raised (red), a page losing control; never
 *  the routine ones. */
export function toasts(ev: Ev, myPage: string | null): boolean {
  if (ev.kind === 'refusal') return true
  if (ev.kind === 'fault') return ev.what === 'raised'
  if (ev.kind === 'lease') return !!ev.forced && (ev.was === myPage || ev.holder === myPage)
  return false
}

/** One line for an event (Activity, toasts), plain words. */
export function describe(ev: Ev, myPage: string | null = null): string {
  const who = (p?: string | null) => !p ? 'no page' : p === myPage ? 'this page' : 'page ' + p
  switch (ev.kind) {
    case 'refusal': return ev.source === 'tool' ? `${ev.why}` : ev.source === 'rally' ? `ping pong · ${ev.why}`  // (a voice tool's / a stage's why says what happened itself)
      : `${(ev.cmd || '').toUpperCase()} refused: ${ev.why}`
    case 'command': return `${(ev.cmd || '').toUpperCase()}${argText(ev.args)} from ${who(ev.by_page)}`
    case 'state': return ev.what === 'gate'
      ? `gate ${ev.now ? ev.now[0] : 'open'}${ev.now && ev.now[1] ? ' · ' + ev.now[1] : ''}`
      : ev.what === 'session' ? `session ${ev.was || '?'} → ${ev.now}${ev.why ? ' · ' + ev.why : ''}`
        : `${String(ev.what || 'state').replace(/_/g, ' ')}: ${ev.now}${ev.why ? ' · ' + ev.why : ''}`  // (contact, skill_set, ...)
    case 'owner': return `moving the robot: ${ev.owner?.label || 'none'}${ev.was ? ` (was ${ev.was.label})` : ''}`
    case 'fault': return FAULT_WORD[ev.what || ''] ? `${FAULT_WORD[ev.what || '']}: ${ev.text}${ev.by_page ? ' · ' + who(ev.by_page) : ''}` : `fault ${ev.what}: ${ev.text}`
    case 'lease': return ev.holder ? `${who(ev.holder)} has control${ev.forced ? ` (taken from ${who(ev.was)})` : ''}` : `${who(ev.was)} let go of control`
  }
  return ev.kind
}
const FAULT_WORD: Record<string, string> = { raised: 'ROBOT FAULT', cleared: 'fault gone (not yet acknowledged)', ack: 'fault acknowledged',
  shelve: 'fault shelved', unshelve: 'fault unshelved', expired: 'fault shelve ran out', logged: 'fault in the vendor log (no page was open)' }
const argText = (a?: Record<string, unknown>) => {
  const xs = Object.entries(a || {}).map(([k, v]) => `${k}=${v}`)
  return xs.length ? ' ' + xs.join(' ') : ''
}

/** Filter chips in Activity. */
export const KINDS: EventKind[] = ['fault', 'refusal', 'state', 'owner', 'lease', 'command']
export function filterEvents(list: Ev[], kinds: Set<EventKind>, q = ''): Ev[] {
  const s = q.trim().toLowerCase()
  return list.filter(e => kinds.has(e.kind) && (!s || describe(e).toLowerCase().includes(s)))
}
