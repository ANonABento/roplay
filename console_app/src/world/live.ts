/* Honesty about liveness: everything the page draws is either LIVE (the robot's joints, head colour, depth, LiDAR, the
   arm status: seconds old at most) or REMEMBERED from a look (the masks, the look's points, the fitted shapes, the item
   colours on the live points) or from a rehearsal (the twin, the ghost, the path, the grips). A remembered thing always
   says where it came from and how old it is ("look 14:02:11 · 35 s ago"), and is drawn apart from the live ones.
   Pure, tested in live.test.ts. */

/** "20261208_140211" -> "14:02:11" (the robot's wall clock, as the eyes named the look). */
export function stampClock(stamp: string | null | undefined): string {
  const m = (stamp || '').match(/^\d{8}_(\d\d)(\d\d)(\d\d)$/)
  return m ? `${m[1]}:${m[2]}:${m[3]}` : (stamp || '')
}

/** "20261208_140211" -> epoch s, read as local time (the same way the console reads its log lines' times: replay). */
export function stampEpoch(stamp: string | null | undefined): number | null {
  const m = (stamp || '').match(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/)
  if (!m) return null
  return new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime() / 1000
}

/** 35 -> "35 s ago", 300 -> "5 min ago", 7300 -> "2 h ago"; a few seconds into the future (clock skew) reads "now". */
export function agoText(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return 'age unknown'
  if (s < 2) return 'just now'
  if (s < 90) return `${Math.round(s)} s ago`
  if (s < 90 * 60) return `${Math.round(s / 60)} min ago`
  if (s < 48 * 3600) return `${Math.round(s / 3600)} h ago`
  return `${Math.round(s / 86400)} d ago`
}

export type Fresh = 'fresh' | 'aging' | 'stale'
/** A look this young is still a fair picture of the table (a person may have moved something since, so even "fresh" is
 *  drawn as remembered); older ones grow louder. */
export const FRESH_S = 15, STALE_S = 60
export const freshness = (ageS: number | null): Fresh => ageS == null || ageS >= STALE_S ? 'stale' : ageS >= FRESH_S ? 'aging' : 'fresh'

export interface SourceLabel { kind: 'look' | 'rehearsal' | 'live'; text: string; clock: string; ageS: number | null; level: Fresh; title: string }

/** A look's label: "look 14:02:11 · 35 s ago". `at` is when it was taken on the robot's clock (live: its scene file's
 *  mtime; replay: its stamp), `now` the robot's clock now (live) or the scrubber's time (replay). */
export function lookLabel(look: { stamp: string } | null | undefined, at: number | null | undefined, now: number): SourceLabel | null {
  if (!look) return null
  const age = at == null ? null : Math.max(0, now - at), clock = stampClock(look.stamp)
  return { kind: 'look', clock, ageS: age, level: freshness(age), text: `look ${clock} · ${agoText(age)}`,
    title: `Remembered from the eyes' look of ${clock} (${agoText(age)}): not live. Masks, look points, fitted shapes and the item colours `
      + 'on the live points all come from that one frame; the live head camera and depth may show something else now.' }
}

/** A rehearsal (pick record) label: "rehearsal 14:02:40 · 5 s ago". */
export function rehearsalLabel(pick: { name: string; mtime: number } | null | undefined, now: number): SourceLabel | null {
  if (!pick) return null
  const m = pick.name.match(/(\d{8}_\d{6})/), clock = m ? stampClock(m[1]) : '', age = Math.max(0, now - pick.mtime)
  return { kind: 'rehearsal', clock, ageS: age, level: freshness(age), text: `rehearsal ${clock} · ${agoText(age)}`,
    title: `From the rehearsal record ${pick.name} (${agoText(age)}): the twin it ran in, the ghost, the path and the grips.` }
}

/** Where each world layer's data comes from. */
export const LAYER_SOURCE: Record<string, 'live' | 'look' | 'rehearsal' | 'later'> = {
  robot: 'live', frustum: 'live', depth: 'live', lidar: 'live',
  lookpts: 'look', fitted: 'look', std: 'look',
  twin: 'rehearsal', obst: 'rehearsal', ghost: 'rehearsal', path: 'rehearsal', grips: 'rehearsal',
  map: 'later', places: 'live',
}

/** The head's joints moved since a look (the look's frame no longer lines up with the live view)? Largest change, rad. */
export function headMoved(lookJoints: Record<string, number> | null | undefined, live: Record<string, number> | null | undefined): number | null {
  if (!lookJoints || !live) return null
  let worst = 0, any = false
  for (const [n, v] of Object.entries(lookJoints)) {
    if (!/head|waist|body|lift|torso/i.test(n) || live[n] == null) continue
    any = true; worst = Math.max(worst, Math.abs(live[n] - v))
  }
  return any ? worst : null
}

export interface WorldBadge { kind: 'warn' | 'look'; level: Fresh; text: string; title: string }
/** The one badge on the 3D world, only when the picture may mislead: no live data, the head moved since the look, or
 *  the look on show has aged. Nothing otherwise. (kind 'look': the look's own label, drawn as it is.) */
export function worldBadge(w: { robotLive: boolean; wantsDepth: boolean; depthFresh: boolean; look: SourceLabel | null; headMovedRad: number | null; showsLook: boolean }): WorldBadge | null {
  if (!w.robotLive) return { kind: 'warn', level: 'stale', text: 'no live robot data', title: 'No joints from the robot: the robot drawn here is not where the real one is' }
  if (w.wantsDepth && !w.depthFresh) return { kind: 'warn', level: 'aging', text: 'no live depth', title: 'The live depth layer is on, but no depth frame has come for a while' }
  if (!w.look || !w.showsLook) return null
  if (w.headMovedRad != null && w.headMovedRad > 0.02) return { kind: 'warn', level: 'aging', text: `head moved ${(w.headMovedRad * 57.3).toFixed(0)}° since the look`,
    title: "The head (or waist) has moved since the look: the look's frame no longer lines up with the live view" }
  if (w.look.level !== 'fresh') return { kind: 'look', level: w.look.level, text: w.look.text, title: w.look.title }
  return null
}
