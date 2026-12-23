/* The DOM side of lib/fit.ts: a row whose chips are marked `data-fit` (with `data-prio`) and hold their texts as
   `<Forms>` (one `data-form` span each; CSS shows the one in the chip's `data-show`). Fitted again when the row is
   resized or a chip's text changes (the texts change at most a few times a second; a fit is a few layout reads of one
   row). It only sets attributes: React never re-renders for it. */
import { useLayoutEffect, type ReactNode, type RefObject } from 'react'
import { fit } from '../lib/fit'

/** A chip's texts, longest first. Only the one the row fits is shown. */
export function Forms({ forms }: { forms: ReactNode[] }) {
  return <>{forms.map((f, i) => <span key={i} data-form={i}>{f}</span>)}</>
}

const SLACK_PX = 1  // sub-pixel rounding
const over = (e: Element) => e.scrollWidth > e.clientWidth + SLACK_PX

export function useFit(ref: RefObject<HTMLElement>) {
  useLayoutEffect(() => {
    const row = ref.current
    if (!row) return
    const run = () => {
      const els = [...row.querySelectorAll<HTMLElement>('[data-fit]')]
      const boxes = [...row.querySelectorAll<HTMLElement>('[data-fitbox]')]  // inner boxes that clip their text (the state line)
      const items = els.map(e => ({ prio: Number(e.dataset.prio || 9), at: 0, n: Math.max(1, e.querySelectorAll('[data-form]').length) }))
      fit(items, () => over(row) || els.some(over) || boxes.some(over), (i, at) => { els[i].dataset.show = String(at) })
    }
    run()
    // both observers call back before the next paint (a mutation's in the same task's microtasks): a row never shows,
    // nor is read in, an unfitted state. Text and class changes (a chip turning bold) re-fit; our own data-show does not.
    const ro = new ResizeObserver(run)
    ro.observe(row)
    const mo = new MutationObserver(run)
    mo.observe(row, { childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ['class'] })
    return () => { ro.disconnect(); mo.disconnect() }
  }, [ref])
}
