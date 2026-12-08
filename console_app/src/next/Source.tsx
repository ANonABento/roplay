/* Where a picture comes from, said on it: LIVE (pulsing dot) or a look / rehearsal with its clock and age, styled apart
   (dashed, amber as it ages). And the live projection drawn over the live head image. */
import { now } from '../store'
import { use3, get3 } from '../v3/store3'
import { useTick } from '../components/util'
import { itemColours } from '../v3/palette'
import { lookLabel, rehearsalLabel, stampEpoch, type SourceLabel } from './live'
import { LIVE } from './livestate'
import type { LiveStatus } from './project'

/** The robot's clock now (live), or the scrubber's time (replay). */
export const clockNow = () => get3().replayAt ?? now()

export function useLookLabel(): SourceLabel | null {
  useTick(1000)
  const look = use3(s => s.look), replayAt = use3(s => s.replayAt)
  if (!look) return null
  return lookLabel(look, replayAt != null ? stampEpoch(look.stamp) : look.mtime, replayAt ?? now())
}
export function useRehearsalLabel(): SourceLabel | null {
  useTick(1000)
  const pick = use3(s => s.world?.pick || null), replayAt = use3(s => s.replayAt)
  if (!pick) return null
  const m = pick.name.match(/(\d{8}_\d{6})/)
  return rehearsalLabel(replayAt != null && m ? { name: pick.name, mtime: stampEpoch(m[1]) ?? pick.mtime } : pick, replayAt ?? now())
}

export function Badge({ L, short, className }: { L: SourceLabel | null; short?: boolean; className?: string }) {
  if (!L) return null
  return <span className={`src3 ${L.kind} ${L.level} ${className || ''}`} title={L.title}>
    <svg viewBox="0 0 12 12" width="11" height="11" aria-hidden><circle cx="6" cy="6" r="4.6" /><path d="M6 3.4V6l1.8 1.2" /></svg>
    {short ? `${L.clock} · ${L.text.split(' · ')[1]}` : L.text}</span>
}
export function LiveBadge({ text, title }: { text: string; title?: string }) {
  return <span className="src3 live" title={title || 'Live: from the robot now'}><i />{text}</span>
}

export const STATUS_WORD: Record<LiveStatus, string> = { here: 'still there', 'moved?': 'moved?', blocked: 'covered', 'out of view': 'out of view', 'no depth': 'no live depth' }
export const STATUS_TIP: Record<LiveStatus, string> = {
  here: 'The live depth still lands on this item where the look put it',
  'moved?': 'The live depth sees past where this item was: it may have moved or been taken',
  blocked: 'Something nearer covers where this item was (a hand, the arm): can\'t tell',
  'out of view': 'Where this item was is outside the live head camera\'s view now',
  'no depth': 'No live depth to check against (replay, or the depth is off)',
}
export const statusColour = (st: LiveStatus | undefined, item: string) => st === 'moved?' ? '#ef4444' : st === 'blocked' ? '#94a3b8' : item

/** Draw the look's items, projected into the live head camera, over a live head image drawn at rect r (image px -> canvas). */
export function drawLiveOutlines(g: CanvasRenderingContext2D, r: { dx: number; dy: number; s: number }, imgW: number) {
  const s = get3(), H = s.rig?.cams.head
  if (!H || LIVE.look !== s.look?.stamp) return
  const k = imgW / H.size[0], cols = itemColours(s.look?.legend || [], s.look?.chosen), dpr = Math.min(devicePixelRatio || 1, 2)
  g.save(); g.setLineDash([5 * dpr, 3 * dpr]); g.lineWidth = 1.6 * dpr
  g.font = `600 ${Math.round(10 * dpr)}px JetBrains Mono, monospace`; g.textBaseline = 'bottom'
  for (const it of LIVE.items) {
    if (!it.colour.hull.length || !it.colour.box) continue
    const c = statusColour(it.check.status, cols[it.name] || '#e2e8f0')
    g.strokeStyle = c; g.beginPath()
    it.colour.hull.forEach(([u, v], i) => { const x = r.dx + u * k * r.s, y = r.dy + v * k * r.s; if (i) g.lineTo(x, y); else g.moveTo(x, y) })
    g.closePath(); g.stroke()
    const [x0, y0] = it.colour.box, tx = r.dx + x0 * k * r.s, ty = r.dy + y0 * k * r.s - 2
    const t = it.check.status === 'here' ? it.name : `${it.name} ${STATUS_WORD[it.check.status]}`
    g.lineWidth = 3; g.setLineDash([]); g.strokeStyle = 'rgba(0,0,0,.8)'; g.strokeText(t, tx, ty); g.fillStyle = c; g.fillText(t, tx, ty)
    g.setLineDash([5 * dpr, 3 * dpr]); g.lineWidth = 1.6 * dpr
  }
  g.restore()
}

export function useLiveVer() { return use3(s => s.liveVer) }
