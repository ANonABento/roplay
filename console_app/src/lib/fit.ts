/* Fitting the chrome's chips to the laptop's width (polish 12-14 #1). A chip never cuts a word: each has its forms,
   longest first, all whole words ("LLM: not responding" / "LLM" / "3 issues"), and its full text in its tooltip. When
   the row is too narrow, chips step down one form at a time: every chip takes its first step before any takes a second,
   and within a step the lowest priority goes first (prio 1 = keeps its long words longest). Pure: ui/useFit.ts measures
   the row and applies the forms. */

export interface FitItem { prio: number; at: number; n: number }  // at: the form shown (0 = longest); n: how many forms

/** The item to shorten next, or -1 when every item is at its shortest. */
export function nextShorten(items: FitItem[]): number {
  let best = -1
  items.forEach((it, i) => {
    if (it.at >= it.n - 1) return
    const b = best < 0 ? null : items[best]
    if (!b || it.at < b.at || (it.at === b.at && it.prio > b.prio)) best = i
  })
  return best
}

export const FIT_MAX_STEPS = 64  // a guard: a row has a handful of chips with at most three forms each

/** Longest forms first, then step down until nothing overflows (or nothing can shorten further). */
export function fit(items: FitItem[], overflows: () => boolean, apply: (i: number, at: number) => void): void {
  items.forEach((it, i) => { it.at = 0; apply(i, 0) })
  for (let k = 0; k < FIT_MAX_STEPS && overflows(); k++) {
    const i = nextShorten(items)
    if (i < 0) return
    items[i].at++
    apply(i, items[i].at)
  }
}
