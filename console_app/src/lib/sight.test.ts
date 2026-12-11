import { describe, expect, it } from 'vitest'
import { didText, frameUrl, gestureOf, sightMarker, skipText, startedBy, timeText } from './sight'

describe('sight', () => {
  it('marks only a glance that acted', () => {
    expect(sightMarker({ sight: 'glance', answer: 'acted', seen: 'two people waving', said: 'Hello there!', calls: ['act(clip=wave)'] }))
      .toBe('two people waving → "Hello there!" + wave')
    expect(sightMarker({ sight: 'glance', answer: 'nothing' })).toBeNull()
    expect(sightMarker({ sight: 'skip', why: 'no change' })).toBeNull()
  })
  it('says what was done and why a glance was skipped', () => {
    expect(gestureOf('act(clip=nod)')).toBe('nod')
    expect(didText({ sight: 'glance', calls: ['act(clip=bow)'] })).toBe('bow')
    expect(didText({ sight: 'glance' })).toBe('nothing')
    expect(skipText({ sight: 'skip', why: 'no change', n: 3 })).toBe('skipped: no change ×3')
    expect(skipText({ sight: 'skip', why: 'busy: speaking', n: 1 })).toBe('skipped: busy: speaking')
    expect(startedBy('trigger: hand_up')).toBe('hand up')
    expect(frameUrl('20261210_120000/00001_2.jpg')).toBe('/sight/20261210_120000/00001_2.jpg')
    expect(timeText({ sight: 'glance', latency_ms: 710 })).toBe('710 ms')
    expect(timeText({ sight: 'glance', latency_ms: 46745, est_ms: 1775 })).toBe('1.8 s est. (46.7 s here)')
  })
})
