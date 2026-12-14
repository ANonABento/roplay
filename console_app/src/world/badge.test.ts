import { describe, expect, it } from 'vitest'
import { lookLabel, worldBadge } from './live'

describe('the one badge on the world', () => {
  const look = (age: number) => lookLabel({ stamp: '20261208_140211' }, 1000, 1000 + age)
  const base = { robotLive: true, wantsDepth: true, depthFresh: true, look: look(3), headMovedRad: 0, showsLook: true }
  it('is silent when all is live and the look is fresh', () => { expect(worldBadge(base)).toBeNull() })
  it('says the worst thing only', () => {
    expect(worldBadge({ ...base, robotLive: false, headMovedRad: 1 })!.text).toBe('no live robot data')
    expect(worldBadge({ ...base, depthFresh: false })!.text).toBe('no live depth')
    expect(worldBadge({ ...base, wantsDepth: false, depthFresh: false })).toBeNull()
    expect(worldBadge({ ...base, headMovedRad: 0.2 })!.text).toBe('head moved 11° since the look')
    expect(worldBadge({ ...base, look: look(120) })).toMatchObject({ kind: 'look', level: 'stale' })
  })
  it('an old look that is not on show is not worth a badge', () => {
    expect(worldBadge({ ...base, look: look(120), showsLook: false })).toBeNull()
    expect(worldBadge({ ...base, look: null })).toBeNull()
  })
})
