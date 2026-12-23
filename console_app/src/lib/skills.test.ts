import { describe, expect, it } from 'vitest'
import { allows, cards, setsOf, sideAction, skillsLine, unwatchedIds, type Side, type SkillView } from './skills'

const side = (id: string, allow: string[], o: Partial<Side> = {}): Side => ({ id, allow, source: 'config', config: allow, watched: {}, diff: { added: [], removed: [] }, ...o })
const view = (o: Partial<SkillView> = {}): SkillView => ({
  persona: side('mateo', ['gesture:nod', 'gesture:wave', 'gesture:gangnam', 'tool:*', 'place:*'], { source: 'edited', diff: { added: ['gesture:gangnam'], removed: [] } }),
  scenario: side('social', ['tool:act', 'gesture:*', 'place:*']),
  effective: { in: ['gesture:nod', 'gesture:wave', 'gesture:gangnam', 'tool:act'], removed_by_persona: ['gesture:bow'], not_in_scenario: ['tool:follow'],
    unavailable: [{ id: 'gesture:moon', why: 'not in the robot\'s gesture registry' }],
    rows: [{ id: 'gesture:bow', kind: 'gesture', name: 'bow', state: 'removed_by_persona', why: '' }, { id: 'gesture:wave', kind: 'gesture', name: 'wave', state: 'in', why: '' },
      { id: 'tool:follow', kind: 'tool', name: 'follow', state: 'not_in_scenario', why: '' }, { id: 'gesture:moon', kind: 'gesture', name: 'moon', state: 'unavailable', why: 'x' }] },
  catalog: { gesture: ['nod', 'wave', 'gangnam', 'bow'], tool: ['act', 'follow'], place: null }, safe_default: [], ...o,
})

describe('skill sets on the page (M6b)', () => {
  it('the Session row counts what the brain gets and what each side removed', () => {
    const l = skillsLine(view(), 'Mateo')
    expect(l.text).toBe('3 gestures · 1 tools · 1 removed by Mateo · 1 unavailable')
    expect(l.help).toContain('1 added without watching the preview')
    expect(skillsLine(null, 'x').level).toBe('warn')
  })
  it('not watched: persona additions whose preview was not played', () => {
    expect(unwatchedIds(view())).toEqual(['gesture:gangnam'])
    expect(unwatchedIds(view({ persona: { ...view().persona, watched: { 'gesture:gangnam': true } } }))).toEqual([])
  })
  it('add / remove per side; a wildcard grants it and is not edited per item', () => {
    const v = view()
    expect(sideAction(v.persona, 'persona', 'gesture:bow', true).cmd).toEqual({ cmd: 'skillset_edit', side: 'persona', id: 'mateo', add: ['gesture:bow'], watched: { 'gesture:bow': true } })
    expect(sideAction(v.persona, 'persona', 'gesture:wave', false).cmd).toEqual({ cmd: 'skillset_edit', side: 'persona', id: 'mateo', remove: ['gesture:wave'] })
    expect(sideAction(v.scenario, 'scenario', 'gesture:bow', false)).toMatchObject({ cmd: null, why: 'the scenario allows every gesture' })
    expect(allows(['gesture:*'], 'gesture:x') && !allows(['gesture:*'], 'tool:x')).toBe(true)
  })
  it('cards: the set first, then removed, unavailable, not in the scenario; filtered by kind and words', () => {
    expect(cards(view(), 'all', '').map(r => r.name)).toEqual(['wave', 'bow', 'moon', 'follow'])
    expect(cards(view(), 'tool', '').map(r => r.name)).toEqual(['follow'])
    expect(cards(view(), 'all', 'wa').map(r => r.name)).toEqual(['wave'])
  })
  it('the reverse link: which sets have a skill, wildcards counted', () => {
    const idx = { 'gesture:wave': { persona: ['mateo'], scenario: [] }, 'gesture:*': { persona: [], scenario: ['social'] } }
    expect(setsOf(idx, 'gesture:wave')).toEqual({ persona: ['mateo'], scenario: ['social'] })
    expect(setsOf(null, 'gesture:wave')).toEqual({ persona: [], scenario: [] })
  })
})
