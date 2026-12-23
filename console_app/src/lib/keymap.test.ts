import { describe, expect, it } from 'vitest'
import { KEYMAP, keyClashes, pageOfKey, PAGE_KEYS, sheetGroups, type KeyDef } from './keymap'

describe('the keymap', () => {
  it('no page key hides a key that works everywhere, and no key is bound twice in one place', () => {
    expect(keyClashes()).toEqual([])
  })
  it('the check itself sees a clash', () => {
    const bad: KeyDef[] = [...KEYMAP, { keys: ['l'], what: 'log level', scope: 'System', group: 'Robot' }]
    expect(keyClashes(bad).join()).toMatch(/'l' on System .* hides the global 'Live'/)
  })
  it('Live is L, and O (the old Operate) still opens it; K opens Skills', () => {
    expect(pageOfKey('l')).toBe('Operate'); expect(pageOfKey('o')).toBe('Operate'); expect(pageOfKey('k')).toBe('Skills')
    expect(PAGE_KEYS.Operate.label).toBe('Live')
  })
  it('the safety keys and the palette are on the sheet', () => {
    const rows = sheetGroups().flatMap(([, r]) => r.map(x => x[0]))
    for (const k of ['Esc', 'Space', 'R', 'E', 'G', '⌘K / Ctrl K']) expect(rows).toContain(k)
  })
})
