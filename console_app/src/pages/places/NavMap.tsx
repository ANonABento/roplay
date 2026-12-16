/* The nav map (Places and Live's Nav layout; plan console_redesign_1213 f4, M10): the venue from above (GET /nav/map:
   tables, the bin, the stations), the places (nav4: a place's stand-off, when it has one, as a small square with a
   dotted line to where it finishes), where the base is and where it goes, its trail. +x (toward the customer)
   is up, +y left, as the LiDAR minimap. Grey first (ISA-101): the robot and the target are drawn in ink, a selection is
   a thicker ring, never a colour; amber only when the lane's data is old (NoData).

   Interactive (Places): a click on a place selects it; a click on the floor starts a new place there and a drag aims
   it (its heading), then the page names it. Drawn on change only (a nav message, at most the lane's 5 Hz; a resize; a
   selection), all on this laptop. */
import { useEffect, useRef, useState } from 'react'
import { getJson } from '../../lib/http'
import { ageWord, aimYaw, fit, inBounds, itemAlpha, jobLabel, laneState, placeSpots, pushTrail, rectCorners, toMap, toPx, yawPx, type NavMap as Map, type NavMsg, type Pose, type View } from '../../lib/navmap'
import { useStore } from '../../lib/store'

let mapP: Promise<Map> | null = null
/** The venue, read once per page load (it changes only with the code). */
export function loadNavMap(): Promise<Map> {
  if (!mapP) mapP = getJson<Map>('/nav/map').catch(e => { mapP = null; throw e })
  return mapP
}
export function useNavMap(): Map | null | string {
  const [m, setM] = useState<Map | null | string>(null)
  useEffect(() => { loadNavMap().then(setM, e => setM(`the map did not load: ${(e as Error).message}`)) }, [])
  return m
}

const PICK_PX = 14  // a click within this of a place selects it
const ARROW_PX = 9  // the base's heading arrow
const BASE_RADIUS_M = 0.4  // the base's footprint as drawn: roplay/sim/venue.py ROBOT_RADIUS (0.40 m to the front)
const trail: [number, number][] = []  // one trail per page (the base's own path; the map redraws it)

export interface Draft { x: number; y: number; yaw: number }
export function NavMap({ interactive = false, selected = null, onSelect, draft = null, onDraft, labels = true, items = false, focus = null }: {
  interactive?: boolean; selected?: string | null; onSelect?: (name: string | null) => void
  draft?: Draft | null; onDraft?: (d: Draft | null) => void; labels?: boolean
  items?: boolean; focus?: string | null  // the last-seen items layer; a suggestion to ring (its id)
}) {
  const cv = useRef<HTMLCanvasElement>(null)
  const map = useNavMap()
  const nav = useStore(s => s.nav)
  const [size, setSize] = useState(0)
  const drag = useRef<{ from: [number, number] } | null>(null)
  const [aim, setAim] = useState<Draft | null>(null)
  useEffect(() => {
    const el = cv.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize(n => n + 1)); ro.observe(el)
    return () => ro.disconnect()
  }, [])
  if (nav?.live) pushTrail(trail, nav.pose)
  useEffect(() => { if (cv.current && map && typeof map !== 'string') draw(cv.current, map, nav, selected, aim || draft, labels, items, focus) }, [map, nav, selected, draft, aim, size, labels, items, focus])

  const view = (): View | null => {
    const el = cv.current
    if (!el || !map || typeof map === 'string') return null
    const dpr = Math.min(devicePixelRatio || 1, 2)
    const v = fit(map.bounds, el.clientWidth * dpr, el.clientHeight * dpr)
    return { ...v, s: v.s / dpr, cx: v.cx / dpr, cy: v.cy / dpr }
  }
  const at = (e: React.PointerEvent): [number, number] | null => {
    const v = view(), r = cv.current!.getBoundingClientRect()
    return v ? toMap(v, e.clientX - r.left, e.clientY - r.top) : null
  }
  const placeAt = (e: React.PointerEvent): string | null => {
    const v = view(), r = cv.current!.getBoundingClientRect()
    if (!v) return null
    let best: string | null = null, bd = PICK_PX
    for (const p of nav?.places || []) {
      const f = placeSpots(p).final, [px, py] = toPx(v, f[0], f[1]), d = Math.hypot(px - (e.clientX - r.left), py - (e.clientY - r.top))
      if (d < bd) { bd = d; best = p.name }
    }
    return best
  }
  const handlers = interactive ? {
    onPointerDown: (e: React.PointerEvent) => {
      if (e.button) return
      const hit = placeAt(e)
      if (hit) { onSelect?.(hit === selected ? null : hit); return }
      const p = at(e)
      if (!p || typeof map === 'string' || !map || !inBounds(map.bounds, p[0], p[1])) return
      e.currentTarget.setPointerCapture?.(e.pointerId)
      drag.current = { from: p }
      setAim({ x: p[0], y: p[1], yaw: 0 })
    },
    onPointerMove: (e: React.PointerEvent) => {
      if (!drag.current) return
      const p = at(e), f = drag.current.from
      if (p) setAim({ x: f[0], y: f[1], yaw: aimYaw(f, p) ?? 0 })
    },
    onPointerUp: () => { if (drag.current && aim) onDraft?.(aim); drag.current = null; setAim(null) },
    onPointerCancel: () => { drag.current = null; setAim(null) },
  } : {}
  const st = laneState(nav)
  return <div className="pl-map" data-lane={st.level}>
    <canvas ref={cv} {...handlers} className={interactive ? 'pl-cv pl-click' : 'pl-cv'} aria-label="The nav map: the venue, the places and the base" />
    {typeof map === 'string' ? <span className="pl-msg">{map}</span> : !map ? <span className="pl-msg">Loading the map…</span> : null}
    <span className="pl-tag" title={st.why}>{map && typeof map !== 'string' ? map.map_id : ''} · base {st.word}{nav?.live && nav.speed != null ? ` · ${nav.speed.toFixed(2)} m/s` : ''}</span>
  </div>
}

/** Read a CSS custom property off the canvas (the theme's tokens: the map has no colours of its own). */
const cssv = (css: CSSStyleDeclaration, k: string, d: string) => css.getPropertyValue(k).trim() || d

function draw(el: HTMLCanvasElement, m: Map, nav: NavMsg | null, selected: string | null, draft: Draft | null, labels: boolean, items = false, focus: string | null = null) {
  const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(el.clientWidth * dpr), H = Math.round(el.clientHeight * dpr)
  if (!W || !H) return
  if (el.width !== W || el.height !== H) { el.width = W; el.height = H }
  const g = el.getContext('2d')!, css = getComputedStyle(el), v = fit(m.bounds, W, H, 18 * dpr)
  const ink = cssv(css, '--t0', '#e6e8eb'), mute = cssv(css, '--t1', '#a3a9b1'), faint = cssv(css, '--t2', '#767d86')
  const line = cssv(css, '--l1', '#474d55'), floor = cssv(css, '--b2', '#2f3338'), warn = cssv(css, '--warn', '#e0a23a')
  const P = (x: number, y: number) => toPx(v, x, y)
  g.clearRect(0, 0, W, H); g.lineWidth = dpr; g.font = `${11 * dpr}px JetBrains Mono, monospace`; g.textBaseline = 'middle'
  // the floor and its 1 m grid
  const [x0, y0] = P(m.bounds[2], m.bounds[3]), [x1, y1] = P(m.bounds[0], m.bounds[1])
  g.fillStyle = floor; g.fillRect(x0, y0, x1 - x0, y1 - y0)
  g.strokeStyle = line; g.strokeRect(x0, y0, x1 - x0, y1 - y0)
  g.setLineDash([2 * dpr, 4 * dpr])
  for (let x = Math.ceil(m.bounds[0]); x <= m.bounds[2]; x++) { const [a, b] = P(x, m.bounds[1]), [c, d] = P(x, m.bounds[3]); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke() }
  for (let y = Math.ceil(m.bounds[1]); y <= m.bounds[3]; y++) { const [a, b] = P(m.bounds[0], y), [c, d] = P(m.bounds[2], y); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke() }
  g.setLineDash([])
  // tables, the bin
  const poly = (pts: [number, number][], fill: string, stroke: string) => { g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = P(x, y); if (i) g.lineTo(a, b); else g.moveTo(a, b) }); g.closePath(); g.fillStyle = fill; g.fill(); g.strokeStyle = stroke; g.stroke() }
  for (const t of m.tables) {
    poly(rectCorners(t.pose, t.depth, t.length), line, faint)
    if (labels) { const [a, b] = P(t.pose[0], t.pose[1]); g.fillStyle = faint; g.textAlign = 'center'; g.fillText(t.name, a, b) }
  }
  poly(rectCorners([m.bin.pose[0], m.bin.pose[1], m.bin.pose[2]], m.bin.size[0], m.bin.size[1]), line, faint)
  // navigation 3: what the robot saw. A suggested place dashed with a "?" (never a target until accepted), an accepted
  // one thin and solid, a rejected one not at all; the ringed one is the suggestion the page points at
  for (const l of nav?.landmarks || []) {
    if (l.status === 'rejected') continue
    const sug = l.status === 'suggested', on = l.id === focus
    if (sug) g.setLineDash([4 * dpr, 3 * dpr])
    g.lineWidth = (on ? 2.5 : 1) * dpr
    poly(rectCorners([l.x, l.y, l.yaw], l.depth, l.length), 'transparent', on ? ink : mute)
    g.setLineDash([]); g.lineWidth = dpr
    if (labels || on) { const [a, b] = P(l.x, l.y); g.fillStyle = on ? ink : mute; g.textAlign = 'center'; g.fillText(sug ? `${l.name}?` : l.name, a, b + 12 * dpr) }
  }
  if (items) for (const it of nav?.items || []) {
    const [a, b] = P(it.x, it.y), r = 4 * dpr
    g.globalAlpha = itemAlpha(it.conf); g.fillStyle = ink
    g.beginPath(); g.moveTo(a, b - r); g.lineTo(a + r, b); g.lineTo(a, b + r); g.lineTo(a - r, b); g.closePath(); g.fill()
    g.textAlign = 'left'; g.fillText(`${it.label} · ${ageWord(it.age_s)}`, a + 7 * dpr, b); g.globalAlpha = 1
  }
  // the trail, the target line
  if (trail.length > 1) { g.strokeStyle = faint; g.beginPath(); trail.forEach(([x, y], i) => { const [a, b] = P(x, y); if (i) g.lineTo(a, b); else g.moveTo(a, b) }); g.stroke() }
  const pose = nav?.live ? nav.pose : undefined
  if (pose && nav?.target) {
    const [a, b] = P(pose[0], pose[1]), [c, d] = P(nav.target.pose[0], nav.target.pose[1])
    g.strokeStyle = ink; g.setLineDash([6 * dpr, 4 * dpr]); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([])
  }
  // the places: a station hollow, a taught place filled; the selection a thicker ring; the heading a tick
  const mark = (p: Pose, r: number, filled: boolean, stroke: string, w: number) => {
    const [a, b] = P(p[0], p[1]), [hx, hy] = yawPx(p[2])
    g.lineWidth = w * dpr; g.strokeStyle = stroke; g.beginPath(); g.arc(a, b, r * dpr, 0, 7)
    if (filled) { g.fillStyle = stroke; g.fill() } else g.stroke()
    g.beginPath(); g.moveTo(a, b); g.lineTo(a + hx * (r + 8) * dpr, b + hy * (r + 8) * dpr); g.stroke(); g.lineWidth = dpr
  }
  for (const p of nav?.places || []) {
    const sel = p.name === selected, tgt = nav?.target?.name === p.name, sp = placeSpots(p), col = sel || tgt ? ink : mute
    if (sp.standoff) {  // nav4: the vendor's planner stops at the stand-off (a small square), our dock finishes at the place
      const [a, b] = P(sp.standoff[0], sp.standoff[1]), [c, d] = P(sp.final[0], sp.final[1]), r = 3.5 * dpr
      g.strokeStyle = col; g.setLineDash([2 * dpr, 3 * dpr]); g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([])
      g.strokeRect(a - r, b - r, 2 * r, 2 * r)
    }
    mark(sp.final, sel || tgt ? 7 : 5, p.kind !== 'station', col, sel || tgt ? 2.5 : 1.2)
    if (labels || sel) { const [a, b] = P(sp.final[0], sp.final[1]); g.fillStyle = sel ? ink : mute; g.textAlign = 'left'; g.fillText(p.name, a + 10 * dpr, b - 9 * dpr) }
  }
  if (draft) { g.setLineDash([3 * dpr, 3 * dpr]); mark([draft.x, draft.y, draft.yaw], 7, false, ink, 2); g.setLineDash([]) }
  // the base: its footprint to scale (a ring) and a small arrow for its heading (amber when its data is old)
  const p = nav?.pose
  if (p) {
    const old = !nav?.live, [a, b] = P(p[0], p[1]), [hx, hy] = yawPx(p[2]), R = ARROW_PX * dpr
    g.strokeStyle = old ? warn : ink; g.lineWidth = 1.5 * dpr; g.beginPath(); g.arc(a, b, Math.max(R, BASE_RADIUS_M * v.s), 0, 7); g.stroke(); g.lineWidth = dpr
    g.fillStyle = old ? warn : ink; g.beginPath()
    g.moveTo(a + hx * R, b + hy * R); g.lineTo(a - hx * R * 0.6 - hy * R * 0.7, b - hy * R * 0.6 + hx * R * 0.7); g.lineTo(a - hx * R * 0.6 + hy * R * 0.7, b - hy * R * 0.6 - hx * R * 0.7)
    g.closePath(); g.fill()
    if (nav?.job && labels) { g.fillStyle = ink; g.textAlign = 'left'; g.fillText(jobLabel(nav.job), a + R + 4 * dpr, b + R) }
  }
}
