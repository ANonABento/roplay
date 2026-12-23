/* Pictures drawn here from raw data: a live camera tile (the robot's own JPEG, or its depth coloured here), and a
   look's frame with its masks, outlines and labels on top (what marked.png drew on the Thor, now on the laptop). */
import { useEffect, useMemo, useRef, useState } from 'react'
import { feed, type Cam } from '../lib/feed'
import { depthRGBA, type Labels } from './decode'
import { hexRGB, itemColours } from './palette'
import { use3 } from './store3'

function fitDraw(cv: HTMLCanvasElement, draw: (g: CanvasRenderingContext2D, W: number, H: number) => void) {
  const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr)
  if (!W || !H) return
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H }
  const g = cv.getContext('2d')!
  g.clearRect(0, 0, W, H); draw(g, W, H)
}
/** Where an image of iw x ih lands in W x H, kept whole (letterboxed), optionally cropped to a box. */
export function fitRect(iw: number, ih: number, W: number, H: number, crop?: number[] | null) {
  const [sx, sy, sw, sh] = crop ? [crop[0], crop[1], crop[2] - crop[0], crop[3] - crop[1]] : [0, 0, iw, ih]
  const s = Math.min(W / sw, H / sh), dw = sw * s, dh = sh * s
  return { sx, sy, sw, sh, dx: (W - dw) / 2, dy: (H - dh) / 2, dw, dh, s }
}

/** A live camera (JPEG decoded here) or the live depth (coloured here), redrawn as frames come. */
export function LiveTile({ cam, label, onClick, overlay, ver, className, badge }: { cam: Cam; label: string; onClick?: () => void
  overlay?: (g: CanvasRenderingContext2D, r: { dx: number; dy: number; s: number }, imgW: number) => void; ver?: number; className?: string; badge?: React.ReactNode }) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [, bump] = useState(0)
  useEffect(() => {
    const el = cv.current!
    const paint = () => fitDraw(el, (g, W, H) => {
      const b = feed.cams[cam].bmp
      if (!b) return
      const r = fitRect(b.width, b.height, W, H); g.drawImage(b, r.dx, r.dy, r.dw, r.dh)
      overlay?.(g, r, b.width)
    })
    paint()
    const ro = new ResizeObserver(paint); ro.observe(el)
    const off = feed.subFrame(c => { if (c === cam) paint() })
    const iv = setInterval(() => bump(x => x + 1), 1000)
    return () => { ro.disconnect(); off(); clearInterval(iv) }
  }, [cam, ver, overlay])
  const st = feed.cams[cam], fresh = feed.fresh(cam)
  return <div className={'tile3 ' + (className || '')} onClick={onClick}>
    <canvas ref={cv} />
    {badge ? <span className="tsrc">{badge}</span> : <span className="tl">{label}</span>}
    {fresh ? <span className="tr num">{feed.fps(cam).toFixed(0)} fps · {st.age} ms</span> : <span className="none">no frames</span>}
  </div>
}

/** Each label's centre and box in the label image (for names on the picture, and crops). */
export function labelBoxes(L: Labels): Map<number, { cx: number; cy: number; box: number[]; n: number }> {
  const acc = new Map<number, number[]>()
  for (let y = 0; y < L.h; y++) for (let x = 0; x < L.w; x++) {
    const k = L.data[y * L.w + x]
    if (!k) continue
    let a = acc.get(k)
    if (!a) acc.set(k, a = [0, 0, 0, x, y, x, y])
    a[0]++; a[1] += x; a[2] += y; if (x < a[3]) a[3] = x; if (y < a[4]) a[4] = y; if (x > a[5]) a[5] = x; if (y > a[6]) a[6] = y
  }
  return new Map([...acc].map(([k, a]) => [k, { cx: a[1] / a[0], cy: a[2] / a[0], box: [a[3], a[4], a[5] + 1, a[6] + 1], n: a[0] }]))
}

/** The masks as RGBA: each label in its item's colour (see-through), its edge solid; `focus` alone when given. */
export function maskRGBA(L: Labels, cols: (k: number) => string | null, focus = 0): Uint8ClampedArray {
  const o = new Uint8ClampedArray(L.w * L.h * 4), rgb = new Map<number, [number, number, number]>()
  for (let i = 0; i < L.data.length; i++) {
    const k = L.data[i]
    if (!k || (focus && k !== focus)) continue
    let c = rgb.get(k)
    if (!c) { const h = cols(k); if (!h) continue; rgb.set(k, c = hexRGB(h)) }
    const x = i % L.w, y = (i / L.w) | 0
    const edge = x === 0 || y === 0 || x === L.w - 1 || y === L.h - 1 || L.data[i - 1] !== k || L.data[i + 1] !== k || L.data[i - L.w] !== k || L.data[i + L.w] !== k
    o.set([c[0], c[1], c[2], edge ? 255 : 110], i * 4)
  }
  return o
}

/** A look's frame: colour, depth or colour + masks with each item's name; `focus` picks one item (and crops to it). */
export function LookPicture({ mode, focus, crop, names = true, className }: { mode: 'color' | 'depth' | 'masks'; focus?: string | null; crop?: boolean; names?: boolean; className?: string }) {
  const look = use3(s => s.look), ld = use3(s => s.lookData)
  const cv = useRef<HTMLCanvasElement>(null)
  const cols = useMemo(() => itemColours(look?.legend || [], look?.chosen), [look])
  const byIdx = useMemo(() => new Map((look?.legend || []).map(e => [e.i, e.oid])), [look])
  const boxes = useMemo(() => ld?.labels ? labelBoxes(ld.labels) : null, [ld])
  const fIdx = focus ? (look?.legend.find(e => e.oid === focus)?.i ?? 0) : 0
  const named = useMemo(() => new Set((look?.scene?.items || []).map(i => i.name).concat(look?.chosen ? [look.chosen] : [])), [look])  // the items, not the scenery
  const overlay = useMemo(() => {
    if (!ld?.labels || mode !== 'masks') return null
    const L = ld.labels, c = document.createElement('canvas'); c.width = L.w; c.height = L.h
    c.getContext('2d')!.putImageData(new ImageData(maskRGBA(L, k => cols[byIdx.get(k) || ''] || null, fIdx), L.w, L.h), 0, 0)
    return c
  }, [ld, mode, cols, byIdx, fIdx])
  const depthImg = useMemo(() => {
    if (!ld?.depth || mode !== 'depth') return null
    const D = ld.depth, c = document.createElement('canvas'); c.width = D.w; c.height = D.h
    c.getContext('2d')!.putImageData(new ImageData(depthRGBA(D), D.w, D.h), 0, 0)
    return c
  }, [ld, mode])
  useEffect(() => {
    const el = cv.current
    if (!el) return
    const paint = () => fitDraw(el, (g, W, H) => {
      const base = mode === 'depth' ? depthImg : ld?.color
      if (!base) return
      const iw = base.width, ih = base.height
      const fb = crop && fIdx && boxes?.get(fIdx)?.box, pad = 14
      const box = fb ? [Math.max(0, fb[0] - pad), Math.max(0, fb[1] - pad), Math.min(iw, fb[2] + pad), Math.min(ih, fb[3] + pad)] : null
      const r = fitRect(iw, ih, W, H, box)
      g.drawImage(base, r.sx, r.sy, r.sw, r.sh, r.dx, r.dy, r.dw, r.dh)
      if (overlay) g.drawImage(overlay, r.sx, r.sy, r.sw, r.sh, r.dx, r.dy, r.dw, r.dh)
      if (names && overlay && boxes) {
        g.font = `600 ${Math.round(11 * Math.min(devicePixelRatio || 1, 2))}px JetBrains Mono, monospace`; g.textAlign = 'center'; g.textBaseline = 'bottom'
        for (const [k, b] of boxes) {
          const oid = byIdx.get(k)
          if (!oid || (fIdx && k !== fIdx) || !named.has(oid)) continue
          const x = r.dx + (b.cx - r.sx) * r.s, y = r.dy + (b.box[1] - r.sy) * r.s - 3
          g.lineWidth = 3; g.strokeStyle = 'rgba(0,0,0,.75)'; g.strokeText(oid, x, y); g.fillStyle = cols[oid] || '#fff'; g.fillText(oid, x, y)
        }
      }
    })
    paint()
    const ro = new ResizeObserver(paint); ro.observe(el)
    return () => ro.disconnect()
  }, [ld, overlay, depthImg, mode, crop, fIdx, boxes, names, byIdx, cols, look, named])
  return <canvas ref={cv} className={className || 'pic3'} />
}
