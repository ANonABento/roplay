/* Skill sets per persona and scenario, as the page shows them (plan console_redesign_1213 f8, M6b; user 12-13 Q45-Q50).
   The server computes everything (roplay/skillsets.py: the intersection, the defaults, the edits; console/skillview.py
   GET /skillsets); this turns its answer into the Session page's row, the drawer's cards and the edit commands. Pure:
   tested in skills.test.ts. Editing a set moves nothing; it applies at the next Start session. */
import type { Level } from './store'

export type SkillKind = 'gesture' | 'tool' | 'place'
export type SkillState = 'in' | 'removed_by_persona' | 'not_in_scenario' | 'unavailable'
export interface SkillRow { id: string; kind: SkillKind; name: string; state: SkillState; why: string }
export interface Side { id: string; allow: string[]; source: string; config: string[]; watched: Record<string, boolean>; diff: { added: string[]; removed: string[] } }
export interface SkillView { persona: Side; scenario: Side; effective: { in: string[]; removed_by_persona: string[]; not_in_scenario: string[]; unavailable: { id: string; why: string }[]; rows: SkillRow[] }
  catalog: Record<SkillKind, string[] | null>; safe_default: string[] }

export const KIND_WORDS: Record<SkillKind, string> = { gesture: 'Gestures', tool: 'Tools', place: 'Places' }
export const STATE_WORDS: Record<SkillState, string> = { in: 'in', removed_by_persona: 'removed by the persona', not_in_scenario: 'not in the scenario', unavailable: 'unavailable now' }
export const ANY = '*'

/** Does a list allow this id (by itself or its kind's wildcard)? (skillsets.allows) */
export const allows = (allow: string[], id: string) => allow.includes(id) || allow.includes(id.split(':')[0] + ':' + ANY)

/** The Session page's row: how many skills the brain will be offered, and what each side removed. */
export function skillsLine(v: SkillView | null, personaName: string): { level: Level; text: string; help: string } {
  if (!v) return { level: 'warn', text: 'reading the skill sets…', help: '' }
  const e = v.effective, n = (k: SkillKind) => e.in.filter(x => x.startsWith(k + ':')).length
  const parts = [`${n('gesture')} gestures`, `${n('tool')} tools`].concat(v.catalog.place ? [`${n('place')} places`] : [])
  const removed = e.removed_by_persona.length, out = e.unavailable.length
  const text = parts.join(' · ') + (removed ? ` · ${removed} removed by ${personaName}` : '') + (out ? ` · ${out} unavailable` : '')
  const unwatched = unwatchedIds(v).length
  const help = `The brain is offered exactly these (scenario ${v.scenario.id} ∩ ${personaName}'s style)` + (unwatched ? `; ${unwatched} added without watching the preview` : '')
  return { level: e.in.length || v.scenario.allow.length === 0 ? 'ok' : 'warn', text, help }
}

/** Ids on the persona side that were added without their preview watched (Q50: optional; the card says "not watched"). */
export function unwatchedIds(v: SkillView): string[] {
  return v.persona.diff.added.filter(id => !v.persona.watched[id])
}

/** What Add / Remove does for one card on one side: the command, or why not (a wildcard grants it: shown, not editable
 *  per item -- edit the wildcard on the side that has it). */
export function sideAction(side: Side, kind: 'persona' | 'scenario', id: string, watched: boolean):
  { label: string; cmd: Record<string, unknown> | null; why?: string } {
  const has = side.allow.includes(id), any = side.allow.includes(id.split(':')[0] + ':' + ANY)
  if (has) return { label: `Remove from ${kind}`, cmd: { cmd: 'skillset_edit', side: kind, id: side.id, remove: [id] } }
  if (any) return { label: `In ${kind} (all ${id.split(':')[0]}s)`, cmd: null, why: `the ${kind} allows every ${id.split(':')[0]}` }
  return { label: `Add to ${kind}`, cmd: { cmd: 'skillset_edit', side: kind, id: side.id, add: [id], watched: { [id]: watched } } }
}

/** The drawer's cards: the effective rows, filtered by kind and words, the ones in the set first. */
export function cards(v: SkillView, kind: SkillKind | 'all', q: string): SkillRow[] {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean), order: SkillState[] = ['in', 'removed_by_persona', 'unavailable', 'not_in_scenario']
  return v.effective.rows.filter(r => (kind === 'all' || r.kind === kind) && words.every(w => r.name.toLowerCase().includes(w)))
    .sort((a, b) => order.indexOf(a.state) - order.indexOf(b.state) || a.name.localeCompare(b.name))
}

/** Which sets have this skill (Skills' reverse link), from GET /skillsets/index, wildcards counted. */
export function setsOf(index: Record<string, { persona: string[]; scenario: string[] }> | null, id: string): { persona: string[]; scenario: string[] } {
  const own = index?.[id], any = index?.[id.split(':')[0] + ':' + ANY]
  const join = (a?: string[], b?: string[]) => Array.from(new Set([...(a || []), ...(b || [])])).sort()
  return { persona: join(own?.persona, any?.persona), scenario: join(own?.scenario, any?.scenario) }
}
