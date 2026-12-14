/* The chrome's chips in whole words, longest first (polish 12-14 #1; lib/fit.ts picks the one that fits). The full text
   is always the first form, and it is also in the chip's tooltip; the state line's and the owner's changes are in
   Activity too (state / owner events). Pure: tested in chipforms.test.ts. */

/** Drop repeats (a short form equal to a longer one is no step). */
const uniq = (xs: string[]) => xs.filter((x, i) => xs.indexOf(x) === i)

/** The state line's reason: whole, then its head (up to the first ':' / ';' / ' (' / ' · '), then nothing. */
export function reasonForms(why: string): string[] {
  if (!why) return ['']
  const m = why.search(/:|;| \(| · /)
  const head = m > 0 ? why.slice(0, m).trim() : ''
  return uniq([why, ...(head ? [head] : []), ''])
}

/** The health chip: the worst row's name and value, then its name, then the count. `n` counts every row not OK. */
export function healthForms(n: number, name: string | null, value: string): string[] {
  if (!name) return ['Health OK']
  const c = n > 1 ? `${n} · ` : ''
  return uniq([`${c}${name}: ${value}`, `${c}${name}`, n > 1 ? `${n} health issues` : name])
}

/** The owner chip (who moves the robot): "script: play_rally_robot.py", then its kind ("script"). */
export function ownerForms(label: string | null | undefined): string[] {
  if (!label) return ['…']
  const i = label.indexOf(':')
  return uniq([label, i > 0 ? label.slice(0, i) : label])
}

/** The control chip: the round trip, the pages beating, who has control; then shorter, always keeping who has it. */
export function controlForms(lost: boolean, rtt: number | null | undefined, pages: number, who: string): string[] {
  if (lost) return ['LINK LOST']
  const ms = `${rtt ?? '–'} ms`
  return uniq([`${ms} · ${pages} page${pages === 1 ? '' : 's'} · ${who}`, `${ms} · ${who}`, who])
}
