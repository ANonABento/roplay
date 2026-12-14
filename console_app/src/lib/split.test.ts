import { describe, expect, it } from 'vitest'
import { remainder, sod } from './split'

describe('a reply split at its tools', () => {
  it('keeps only the words after what was already shown', () => {
    const full = 'Understood! I will put the can in the bin! All done! The can is in the bin.'
    expect(remainder(full, 'Understood!  I will put the can in the bin!')).toBe('All done! The can is in the bin.')
    expect(remainder(full, '')).toBe(full)
    expect(remainder(full, 'Something else entirely')).toBe(full)  // no match: the whole reply
  })
  it('places a reply wav by the time in its name', () => {
    expect(sod('reply_20261204_093145_906.wav')).toBeCloseTo(9 * 3600 + 31 * 60 + 45.906, 3)
    expect(sod('09:31:45.905')).toBeCloseTo(9 * 3600 + 31 * 60 + 45.905, 3)
    expect(sod('nope')).toBeNull()
  })
})
