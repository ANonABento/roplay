import { describe, expect, it } from 'vitest'
import { codeParts, reflow } from './prose'

describe('config text reflowed', () => {
  it('joins wrapped lines into the list item they belong to', () => {
    const rules = '- The moment the person names something, write it down with `order` (don\'t just talk\n  about it). Then `fetch` each thing.\n  If they change their mind, call `order`.\n- Only bin what they named.'
    expect(reflow(rules)).toEqual([{ kind: 'ul', items: [
      "The moment the person names something, write it down with `order` (don't just talk about it). Then `fetch` each thing. If they change their mind, call `order`.",
      'Only bin what they named.'] }])
  })
  it('keeps paragraphs apart at blank lines, numbered lists as such', () => {
    expect(reflow('You are a robot\nat a table.\n\n1. first\n2. second\nmore')).toEqual([
      { kind: 'p', text: 'You are a robot at a table.' }, { kind: 'ol', items: ['first', 'second more'] }])
    expect(reflow('')).toEqual([])
    expect(reflow(null)).toEqual([])
  })
  it('splits code spans; an unmatched backtick stays text', () => {
    expect(codeParts('call `order` now')).toEqual(['call ', 'order', ' now'])
    expect(codeParts('a ` b')).toEqual(['a ` b'])
  })
})
