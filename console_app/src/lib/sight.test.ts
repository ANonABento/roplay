import { describe, expect, it } from 'vitest'
import { didText, frameUrl, gateText, gestureOf, headSkip, sightMarker, skipText, startedBy, timeText } from './sight'

describe('sight', () => {
  it('marks only a glance that acted', () => {
    expect(sightMarker({ sight: 'glance', answer: 'acted', seen: 'two people waving', said: 'Hello there!', calls: ['act(clip=wave)'] }))
      .toBe('two people waving → "Hello there!" + wave')
    expect(sightMarker({ sight: 'glance', answer: 'nothing' })).toBeNull()
    expect(sightMarker({ sight: 'skip', why: 'nothing changed nearby' })).toBeNull()
  })
  it('says what was done and why a glance was skipped', () => {
    expect(gestureOf('act(clip=nod)')).toBe('nod')
    expect(didText({ sight: 'glance', calls: ['act(clip=bow)'] })).toBe('bow')
    expect(didText({ sight: 'glance' })).toBe('nothing')
    expect(skipText({ sight: 'skip', why: 'nothing changed nearby', n: 3 })).toBe('skipped: nothing changed nearby ×3')
    expect(skipText({ sight: 'skip', why: 'busy: speaking', n: 1 })).toBe('skipped: busy: speaking')
    expect(skipText({ sight: 'skip', why: 'cooldown' })).toBe('skipped: cooldown')
    // the head not the glance's (roplay.social.head_owner)
    const held = { sight: 'skip', why: "head in use: the eyes' look", holder: "the eyes' look", held_s: 4, n: 12 }
    expect(skipText(held)).toBe("skipped: head in use: the eyes' look, 4.0 s ×12")
    expect(skipText({ sight: 'skip', why: 'head moving', speed: 0.3 })).toBe('skipped: head moving')
    expect(headSkip(held) && headSkip({ sight: 'skip', why: 'head settling' })).toBe(true)
    expect(headSkip({ sight: 'skip', why: 'busy: speaking' }) || headSkip({ sight: 'glance', why: 'near change' })).toBe(false)
    expect(startedBy('near change')).toBe('near change')
    expect(startedBy('trigger: hand_up')).toBe('hand up')  // a pose-era line still reads
    expect(gateText({ sight: 'glance', near: 0.234, change: 0.0081 })).toBe('near 23.4% · changed 0.8%')
    expect(gateText({ sight: 'skip', person: false })).toBe('nobody in view')
    expect(gateText({ sight: 'skip' })).toBe('')
    expect(frameUrl('20261210_120000/00001_2.jpg')).toBe('/sight/20261210_120000/00001_2.jpg')
    expect(timeText({ sight: 'glance', latency_ms: 710 })).toBe('710 ms')
    expect(timeText({ sight: 'glance', latency_ms: 46745, est_ms: 1775 })).toBe('1.8 s est. (46.7 s here)')
  })
})
