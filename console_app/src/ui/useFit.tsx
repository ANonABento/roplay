/* The DOM side of lib/fit.ts: a row whose chips are marked `data-fit` (with `data-prio`) and hold their texts as
   `<Forms>` (one `data-form` span each; CSS shows the one in the chip's `data-show`). Fitted again when the row is
   resized or a chip's text changes (at most once a frame; the texts change at most a few times a second). It only sets
   attributes: React never re-renders for it. */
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
    let raf = 0
    const run = () => {
      raf = 0
      const els = [...row.querySelectorAll<HTMLElement>('[data-fit]')]
      const boxes = [...row.querySelectorAll<HTMLElement>('[data-fitbox]')]  // inner boxes that clip their text (the state line)
      const items = els.map(e => ({ prio: Number(e.dataset.prio || 9), at: 0, n: Math.max(1, e.querySelectorAll('[data-form]').length) }))
      fit(items, () => over(row) || els.some(over) || boxes.some(over), (i, at) => { els[i].dataset.show = String(at) })
    }
    const later = () => { if (!raf) raf = requestAnimationFrame(run) }
    run()
    const ro = new ResizeObserver(later)
    ro.observe(row)
    const mo = new MutationObserver(later)  // (attributes are not watched: our own data-show never re-runs it)
    mo.observe(row, { childList: true, characterData: true, subtree: true })
    return () => { ro.disconnect(); mo.disconnect(); if (raf) cancelAnimationFrame(raf) }
  }, [ref])
}
