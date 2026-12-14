/* Robot -> Settings and the chrome's "Running with" strip (plan console_redesign_1213 M2, user 12-13 Q21: every
   setting in one place, no mirrored controls; Q3: the strip is always shown). Pure: the server sends each setting's
   label, choices and when it applies (setup message `info`); this turns that, the live health and the session picks
   into the strip's chips and the read-backs. Tested in settings.test.ts. */
import type { Level } from './store'

export interface SettingInfo { label: string; applies: string[]; choices?: string[]; help?: string }
export interface ContactInfo { need: number; checkout_ms: number; names: Record<string, string> }
export interface Contact { enabled?: boolean; sensitivity?: number; checkout_timeout_ms?: number; at?: number; err?: string }

/** The settings the Motion section edits as a choice (the rest have their own panes: start pose, brain, voice). */
export const MOTION_KEYS = ['speed', 'ready_plans', 'nav', 'nav_speed'] as const

export const appliesText = (inf?: SettingInfo) => inf ? 'applies: ' + inf.applies.join(' · ') : ''

/** The vendor's contact detection as read back (feed.py power.contact), judged against what vendor-limit plays need.
 *  No read-back is NoData (amber, never OK): the feed only runs while a page is open, the getter can fail. */
export function contactView(c: Contact | null | undefined, info: ContactInfo | null | undefined): { text: string; level: Level; title: string } {
  const name = (n?: number) => n == null ? '?' : (info?.names || {})[String(n)] || String(n)
  if (!c) return { text: 'no read-back', level: 'warn', title: 'Contact detection: no read-back (no robot data: the feed runs only while a page is open)' }
  if (c.err) return { text: 'read failed', level: 'warn', title: 'Contact detection: the getter failed: ' + c.err }
  const what = `${name(c.sensitivity)} · ${c.checkout_timeout_ms ?? '?'} ms`
  if (!c.enabled) return { text: 'OFF', level: 'warn', title: `Contact detection is OFF (read back; ${what} when on). Vendor-limit plays need it on at ${name(info?.need)} or higher: turn it on in Robot → Settings → Motion & safety` }
  const low = info && c.sensitivity != null && c.sensitivity < info.need
  return { text: 'ON · ' + what, level: low ? 'warn' : 'ok', title: `Contact detection ON (read back): sensitivity ${what}${low ? `; vendor-limit plays need ${name(info!.need)} or higher` : ''}` }
}

/** Why contact detection may not be switched now, as the page sees it (null: offer it). The robot checks again
 *  (faultdesk.contact_block): only at START or STOPPED (not open, not paused mid-task), nothing moving, nothing busy. */
export function contactBlock(s: { gate: [string, string] | null | undefined; lost: boolean; owner?: { kind: string } | null; homing?: string | null }): string | null {
  if (s.lost || s.gate === undefined) return 'no link to the robot'
  if (s.homing) return 'busy: ' + s.homing
  if (s.gate === null) return 'a task is running: STOP it first'
  if (s.gate[0] === 'pause') return 'paused mid-task: STOP or RESET first'
  if (s.owner && s.owner.kind !== 'none') return `${s.owner.kind} is moving the robot`
  return null
}

export interface Chip { key: string; label: string; value: string; level: Level; title: string; to: string }

export interface StripInput {
  settings: Record<string, any>; info: Record<string, SettingInfo> | null | undefined
  speedText: string | null  // the cap the arm runs under now (speed.ts speedView), when known
  contact: Contact | null | undefined; contactInfo: ContactInfo | null | undefined
  who: string | null  // "social / mateo": the live session's, else the next one's
}
/** Every setting the current or next session uses, one chip each, each pointing at its control. */
export function runningWith(x: StripInput): Chip[] {
  const S = x.settings || {}, inf = (k: string) => (x.info || {})[k]
  const set = (key: string, label: string, value: string, extra = ''): Chip => ({
    key, label, value, level: 'ok', to: 'robot/settings/' + key,
    title: `${inf(key)?.label || label}: ${value}${extra}. ${appliesText(inf(key))}${inf(key)?.help ? '. ' + inf(key)!.help : ''}. Click: Robot → Settings`,
  })
  const cv = contactView(x.contact, x.contactInfo)
  return [
    set('speed', 'speed', (S.speed || '?') + (x.speedText ? ' ' + x.speedText : ''), x.speedText ? ' rad/s (the cap the arm runs under now)' : ''),
    { key: 'contact', label: 'contact', value: cv.text, level: cv.level, title: cv.title + '. Click: Robot → Settings', to: 'robot/settings/contact' },
    set('ready_plans', 'ready', S.ready_plans || '?'),
    set('nav', 'nav', S.nav || '?'),
    set('nav_speed', 'base', S.nav_speed || '?'),
    set('start_pose', 'pose', S.start_pose || '?'),
    set('brain', 'brain', S.brain || '?'),
    { key: 'who', label: 'session', value: x.who || 'none picked', level: 'ok', title: 'Scenario / persona: the live session\'s, else what Start session will use. Click: Session', to: 'setup' },
  ]
}
