/* Pure helpers for the conversation model (conv.ts): splitting a reply at its tools, placing a reply wav. */
const wordsOf = (t: string) => t.split(/\s+/).filter(Boolean)
const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9']/g, '')
/** The words of `full` after the `prefix` already shown (all of `full` when it doesn't start with it). */
export function remainder(full: string, prefix: string): string {
  const f = wordsOf(full), p = wordsOf(prefix).map(norm).filter(Boolean)
  let i = 0, j = 0
  while (j < p.length && i < f.length) { const w = norm(f[i]); if (!w) { i++; continue } if (w !== p[j]) return full.trim(); i++; j++ }
  return j === p.length ? f.slice(i).join(' ') : full.trim()
}
/** "09:31:45.905" or "reply_20261204_093145_906.wav" -> seconds of the day */
export function sod(x: string): number | null {
  let m = x.match(/(\d\d):(\d\d):(\d\d)\.(\d{3})/)
  if (!m) m = x.match(/_\d{8}_(\d\d)(\d\d)(\d\d)_(\d{3})/)
  return m ? +m[1] * 3600 + +m[2] * 60 + +m[3] + +m[4] / 1e3 : null
}
