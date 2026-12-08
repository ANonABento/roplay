/* One colour per item, the same in the 3D world, the masks overlay, the cards and the pipeline: label k of a look's
   legend -> PALETTE[(k - 1) % n]; the chosen item is always red. Calm, distinct on a dark background. */
export const PALETTE = ['#60a5fa', '#34d399', '#fbbf24', '#c084fc', '#22d3ee', '#f472b6', '#a3e635', '#fb923c', '#818cf8', '#2dd4bf', '#facc15', '#e879f9']
export const CHOSEN = '#ef4444'
export const STATE_COLOUR = { ok: '#22c55e', running: '#38bdf8', failed: '#ef4444', pending: '#3f4652' } as const

export function hexRGB(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** name -> colour for a look's legend (label index order), the chosen one red. */
export function itemColours(legend: { i: number; oid: string }[], chosen?: string | null): Record<string, string> {
  const out: Record<string, string> = {}
  for (const e of legend) out[e.oid] = e.oid === chosen ? CHOSEN : PALETTE[(Math.max(1, e.i) - 1) % PALETTE.length]
  return out
}
export const colourOf = (cols: Record<string, string>, name: string, k = 0) => cols[name] || PALETTE[k % PALETTE.length]

/** 256 RGBA entries (label k -> its colour; 0 unused) for the shader's palette texture. */
export function paletteRGBA(legend: { i: number; oid: string }[], chosen?: string | null): Uint8Array {
  const out = new Uint8Array(256 * 4), cols = itemColours(legend, chosen)
  for (let k = 1; k < 256; k++) { const [r, g, b] = hexRGB(PALETTE[(k - 1) % PALETTE.length]); out.set([r, g, b, 255], k * 4) }
  for (const e of legend) if (e.i > 0) { const [r, g, b] = hexRGB(cols[e.oid]); out.set([r, g, b, 255], e.i * 4) }
  return out
}
