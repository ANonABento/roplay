/* The real arm, live: what its process publishes (roplay/runtime/g2/arm_status.py, sent on /ws as {"t": "arm"} at up
   to 4 Hz while it moves): the tracking strip (tube, gap to plan, speed against the cap, clipped ticks, the speed class
   the plan runs now, lookahead lead) and the hand (held / empty, the last grip, the in-hand check, the contact watch).
   Pure functions, tested in arm.test.ts. Read-only. */
import type { Level } from './store'

export interface ArmTracking {
  moving?: boolean; streaming?: boolean; held?: boolean; class?: string | null
  tube_rad?: number | null; tube_now_mrad?: number | null; tube_max_mrad?: number | null
  plan_gap_now_mrad?: number | null; plan_gap_max_mrad?: number | null
  speed_now_rad_s?: number | null; top_speed_rad_s?: number | null; req_top_speed_rad_s?: number | null; cap_top_rad_s?: number | null
  clipped_ticks?: number; checked?: number; refused?: number; last_refused?: string | null; stops?: number; rejoins?: number
}
export interface ArmGrip { item?: string; grip?: string; result?: string; gap_m?: number | null; item_width_m?: number | null; in_hand_seen?: boolean | null; stall_warning?: string | null; t?: number }
export interface ArmHand {
  holding?: string | null; holding_arm?: string | null; activity?: string; last_grip?: ArmGrip | null
  in_hand_check?: { on?: boolean; last?: { t?: number; held?: boolean; error?: string; [k: string]: unknown } | null }
  contact?: { on?: boolean; now_would_stop_ticks?: number; now_track_max_mrad?: number | null; now_first?: { why?: string } | null
    moves?: number; moves_would_stop?: number; last_alarm?: { what?: string; ticks?: number; first?: { why?: string; t?: number } | null; move?: number } | null }
}
export interface ArmLive {
  t?: number; pid?: number; who?: string; age_s?: number | null; alive?: boolean | null; moving_stale?: boolean; error?: string
  speed?: { mode?: string; cap_rad_s?: number | null; classes?: Record<string, { vel_rad_s?: number | null }> }
  lookahead?: { on?: boolean; mode?: string | null; lead_now_mrad?: number | null; lead_max_mrad?: number | null; lead_ms?: Record<string, number>; frozen?: boolean; source?: string }
  tracking?: ArmTracking; hand?: ArmHand
}

const f1 = (x: number | null | undefined) => x == null ? '—' : x.toFixed(1)

/** The arm's state in a word: moving / held (gate PAUSE) / between moves / idle / ended / none. */
export function armState(a: ArmLive | null | undefined): { word: string; level: Level; title: string } {
  if (!a) return { word: 'no arm', level: 'ok', title: 'No arm process publishing (no real-arm session; the twin publishes nothing)' }
  if (a.error) return { word: 'status error', level: 'warn', title: a.error }
  if (a.alive === false) return { word: 'ended', level: 'ok', title: `The arm process (pid ${a.pid}) has ended` }
  const T = a.tracking || {}
  if (T.moving && a.moving_stale) return { word: 'between moves', level: 'ok', title: `Last tick ${f1(a.age_s)} s ago: a gripper, a look, or the next plan` }
  if (T.moving && T.held) return { word: 'held (PAUSE)', level: 'warn', title: 'The gate holds the arm where it is; RESUME carries the move on' }
  if (T.moving) return { word: 'moving', level: 'ok', title: 'Streaming at 100 Hz; this status at 4 Hz' }
  return { word: 'idle', level: 'ok', title: 'Not streaming' }
}
