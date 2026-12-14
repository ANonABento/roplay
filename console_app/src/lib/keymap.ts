/* The keymap (plan console_redesign_1213 g4, M7): every key of the console in one table, with where it works. The key
   sheet (?) and the palette's key hints are drawn from it, and a test checks that no page's own key shadows a key that
   works everywhere. The safety keys themselves (Space / R / E) are bound in safety.ts and Esc in chrome.ts, unchanged:
   this table only names them. Pure: no DOM. */
import type { Screen } from './store'

export type KeyScope = 'global' | Screen
export interface KeyDef { keys: string[]; what: string; scope: KeyScope; group: string; hold?: boolean }

/** The modifier key shown for the palette (⌘ on a Mac, Ctrl elsewhere); both work everywhere. */
export const PALETTE_KEY = 'k'
export const paletteLabel = (mac: boolean) => (mac ? '⌘' : 'Ctrl ') + PALETTE_KEY.toUpperCase()

/** The page keys (global): one letter each; `alias` keeps an old letter working (O = Live, the page once called
 *  Operate). S / O / Y are also bound in safety.ts (left as they are); the rest by App.tsx from this table. */
export const PAGE_KEYS: Record<Screen | 'Skills', { key: string; alias?: string; label: string }> = {
  Setup: { key: 's', label: 'Session' },
  Operate: { key: 'l', alias: 'o', label: 'Live' },
  Skills: { key: 'k', label: 'Skills (Factory → Library)' },
  Places: { key: 'p', label: 'Places (map, places, go to, the step pad)' },
  Runs: { key: 'u', label: 'Runs (every saved run by day, replay on one time cursor, notes)' },
  System: { key: 'y', label: 'Robot' },
  Factory: { key: 'j', label: 'Factory' },
}

const pageRows: KeyDef[] = Object.values(PAGE_KEYS).map(p => ({ keys: [p.key, ...(p.alias ? [p.alias] : [])], what: p.label, scope: 'global', group: 'Pages' }))

export const KEYMAP: KeyDef[] = [
  { keys: ['Esc'], what: 'STOP (latched) whenever something moves or may move; else it only closes', scope: 'global', group: 'Safety (any page)' },
  { keys: ['Space'], what: 'Tap: PAUSE. Hold 1 s: GO (Ready) / START / RESUME', scope: 'global', group: 'Safety (any page)' },
  { keys: ['r'], what: 'Hold 1 s: RESET to the start pose', scope: 'global', group: 'Safety (any page)', hold: true },
  { keys: ['e'], what: 'Hold 1 s: END SESSION (tap: STOP while starting)', scope: 'global', group: 'Safety (any page)', hold: true },
  { keys: ['g'], what: 'Start session, or retry from the failed step (when none is running)', scope: 'global', group: 'Safety (any page)' },
  { keys: ['⌘K', 'Ctrl K'], what: 'Command palette: every page, setting and robot action (robot motion is a 1 s hold there too)', scope: 'global', group: 'Palette' },
  ...pageRows,
  { keys: ['h'], what: 'Health list', scope: 'global', group: 'Pages' },
  { keys: ['`'], what: 'Activity: refusals, state, owner, control', scope: 'global', group: 'Pages' },
  { keys: ['?'], what: 'This sheet', scope: 'global', group: 'Pages' },
  { keys: ['←', '→'], what: 'Previous / next persona (Persona sheet)', scope: 'Setup', group: 'Session' },
  { keys: ['1–7'], what: 'Show a pipeline stage in the world (Pick layout): capture, segment, 3D, fit, twin, rehearse, replay', scope: 'Operate', group: 'Live' },
  { keys: ['i'], what: 'Open / close the read-outs (gauges, hand, safety so far)', scope: 'Operate', group: 'Live' },
  { keys: ['m'], what: 'Open / close the map (range, stations, the drive step)', scope: 'Operate', group: 'Live' },
  { keys: ['t'], what: 'Conversation: chat / full trace', scope: 'Operate', group: 'Live' },
  { keys: ['c'], what: 'Show / hide the cameras', scope: 'Operate', group: 'Live' },
  { keys: ['0'], what: 'Reset this layout\'s pane sizes', scope: 'Operate', group: 'Live' },
  { keys: ['n'], what: 'Teach a new place: click the map (drag to aim), then name it', scope: 'Places', group: 'Places' },
  { keys: ['←', '→'], what: 'Previous / next mark on the timeline (an event, a warning, a note)', scope: 'Runs', group: 'Runs' },
  { keys: ['f'], what: 'Follow logs', scope: 'System', group: 'Robot' },
  { keys: ['v'], what: 'Log level: All, Warn+, Errors', scope: 'System', group: 'Robot' },
  { keys: ['x'], what: 'Export logs', scope: 'System', group: 'Robot' },
]

/** A single key as the keydown handlers see it (e.key lowercased); '' for a chord or a label such as '1–7'. */
export const plainKey = (k: string) => k.length === 1 ? k.toLowerCase() : k === 'Space' ? ' ' : k === 'Esc' ? 'escape' : ''

/** Keys bound twice in a way that hides one: a page key equal to a key that works on every page (the page's handler
 *  would win there, so the global one would silently not work on that page), or the same key twice in one scope. */
export function keyClashes(map: KeyDef[] = KEYMAP): string[] {
  const out: string[] = []
  const global = new Map<string, string>()
  for (const d of map.filter(x => x.scope === 'global')) for (const k of d.keys.map(plainKey).filter(Boolean)) {
    if (global.has(k)) out.push(`'${k}' twice everywhere: ${global.get(k)} / ${d.what}`)
    global.set(k, d.what)
  }
  const seen = new Map<string, string>()
  for (const d of map.filter(x => x.scope !== 'global')) for (const k of d.keys.map(plainKey).filter(Boolean)) {
    if (global.has(k)) out.push(`'${k}' on ${d.scope} (${d.what}) hides the global '${global.get(k)}'`)
    const id = d.scope + ':' + k
    if (seen.has(id)) out.push(`'${k}' twice on ${d.scope}`)
    seen.set(id, d.what)
  }
  return out
}

/** The key sheet's groups, in table order: [title, [[keys, what]]]. */
export function sheetGroups(map: KeyDef[] = KEYMAP): [string, [string, string][]][] {
  const groups = new Map<string, [string, string][]>()
  for (const d of map) {
    const label = d.keys.map(k => k.length === 1 ? k.toUpperCase() : k).join(' / ')
    groups.set(d.group, [...(groups.get(d.group) || []), [label, d.what]])
  }
  return [...groups.entries()]
}

/** The page a plain key opens, if it is a page key ('skills' for K). */
export function pageOfKey(k: string): Screen | 'Skills' | null {
  for (const [id, p] of Object.entries(PAGE_KEYS)) if (p.key === k || p.alias === k) return id as Screen | 'Skills'
  return null
}
