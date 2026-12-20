# Driving backwards while following (nav-follow2, 12-17)

The user, after robot run 20261218_114611 (follow, gaze on): *"we've mainly considered it moving forward. How do we
control it going backwards? What if I get into a dead end and need to back up, or need to navigate backwards?"* Until
now the follower never reversed (only `back_off` after a blocked drive and the replanning core's 0.3 m back-up did).
Sensors stay the lowest common denominator: the head camera and the two Mid-360 LiDARs. No ultrasonics, no extra
camera.

## What run d showed (replay + ticks)

- The first part worked: a box in front, it stepped round it (`follow: stepping round (+30 deg, 0.32 m ahead)`,
  0.82 m in 5.2 s), then followed.
- Then the user walked **toward** the robot, trying to make it go back round. It held for ~45 s with a gap of
  0.8-1.2 m: holding 624 ticks, 'turn' 234 (the turn guard), 'hold gap' 42, 'watch' 18. Last tick: 0.07 m free ahead.
- **We never commanded a reverse, yet the base reversed by itself.** With vx = 0 the vendor's smart mode backed off at
  up to 0.26 m/s (t = 11.9-12.9 s, 26-27, 36.8, 47.9, 50.9, 52.9 s), each time when the person was within ~1.0 m in
  front. It also crept forward at 0.07-0.08 m/s while we sent only a turn (t = 20.9-23 s). Runs c and 111542 showed the
  same. So **the vendor already gives way on its own, at speeds we don't choose, with no check of ours behind it.**
- **The 0.975 m 'closest while the robot closed in' was not our command.** Our command was 0 (a turn only) on every
  tick it counted. The base moved ~0.1 m/s toward the person on its own. The measure now counts only ticks within 0.6 s
  of a forward command of ours (`follow_replay.closest_robot_caused`). Run d: **1.214 m** (pass). The vendor's own
  closing-in is reported apart (`closest_uncommanded`, 0.975 m) as a flag, not as our bar.

## Behaviour

1. **Give way** (`follow.FollowController`, state `giving way`). The person walks in inside the stand-off: closer than
   1.1 m (`GIVE_WAY_IN`) and moving toward the robot faster than 0.08 m/s (`APPROACH_STILL`), or standing closer than
   1.0 m (`GIVE_WAY_NEAR`). The robot then steps back at min(0.15 m/s, K_GAP·(1.2 − gap) + their approach), turning to
   face them. It stops backing when they stop (and are past 1.0 m) or are back at 1.2 m. The reverse ramps at the
   forward acceleration, and the end of a reverse is a zero command (the base brakes itself).
2. **Boxed in** (`real_nav._follow_smart`). Two triggers:
   - It must turn to face them (bearing past 0.35 rad) and the turn guard has refused for 1.5 s.
   - It is held short of something and no heading clears it (follow_avoid finds none).

   Either way, if 0.3 m of fresh trail lies behind, it **backs out along its trail** at up to 0.15 m/s. Once it has
   backed 0.3 m and a heading clears, it steps round that way and goes on following. Otherwise, at 1.0 m backed, 12 s or
   the end of the trail, the planner's follow takes over: it plans round, and its ladder asks "can't get there" if that
   fails.
3. **Guided back the way it came.** This is give way, sustained: while the person keeps walking at the robot, it keeps
   backing along its trail. It is bounded by the trail. Beyond the trail it stops: there is no floor evidence behind it.
   (Next step, not built: after ~1.5 m of backing with room to turn, a person would turn round and lead. That needs the
   follow to lead the person, a different job.)

## Safety argument

**What sees behind.** Not the head (it faces forward). The rear Mid-360 sits at the rear-right corner (x −0.245 m,
y −0.206 m, z 0.333 m), facing back, pitched ~10° down. From the mount, the lowest ray (−7° in the sensor) points:
- −17° straight behind: a 10 cm box is seen only beyond 0.66 m from the sensor, i.e. ~0.5 m behind the rear edge;
- −12° toward 60° off the back: beyond ~0.93 m;
- −7° to the side: beyond ~1.6 m.

So low things (≤ 10-25 cm) close behind and at the rear corners are invisible. The front LiDAR looks backward pitched
*up*, so it does not help. Taller things (people, chairs, a 0.5 m box) are in the watch's 0.05-0.60 m band at the rear
edge.

**The rule.**
- *Floor evidence:* reverse only over floor the base itself drove within the last 60 s (`backing.Trail`: the odometry
  path of its centre, every 5 cm, stamped). The reverse line's rear-edge point must stay within 0.12 m of trail points
  younger than 60 s; the footprint's 0.66 m swath swept wider than that. Off the trail only 0.10 m is allowed (one small
  step), so a fresh start allows a 0.1 m step back and no more.
- *nav-giveway2, `ROPLAY_GIVEWAY_SEEN=1` (default off):* instead of the trail + its off-trail step, a reverse goes
  over floor with seen_sweep's evidence only (seen clear 20 s, under the footprint 60 s, the start circle; not "seen
  lately"), with the command latency counted, and holds `rear blind` with a spoken line when there is none
  (docs/research/nav_simbench.md §11).
- *Standing things:* the rear watch (`LidarGuard.check((−1, 0), …)`, the same `ObstacleWatch` with its MIN_POINTS and
  2-sweep confirm) stops the reverse in its stopping distance.
- *Speed:* the reverse is capped at **0.15 m/s** (half the 0.3 forward ceiling). It also stays below what stops in the
  trail room and the rear gap at 0.5 m/s² (+ the 0.1 s sweep, + 5 cm). The rear stopping distance at 0.15 m/s is
  ~0.07 m.
- *Arcs:* the turn guard (`turn_guard.sweep_hits`) rolls out the reverse arc (v < 0) against the obstacle points like
  a forward one.
- *Bars:* nothing existing is loosened. The 0.3 m/s ceiling, the 1.15 m robot-caused bar, the stop distances and the
  forward watch are unchanged. Reversing adds the rear watch and the trail rule on top.

**Why a 60 s trail age is acceptable.** In a follow the person is in front of the robot, so things put down behind it
come from someone else. A low object placed on the robot's own path within a minute, then reversed onto within 0.5 m
of the rear edge, is the residual risk. At 0.15 m/s against a ≤ 10 cm object that is a bump, not a fall, and the
vendor's own collision check may also act (unknown, below). Longer ages make that risk grow, and shorter ones make
give-way useless after a pause. The age is a constant to tighten (`TRAIL_AGE_S`). It is not a safety bar, and it is
only ever tightened.

**Not covered:** a pet or a small child walking in close behind at the rear-left corner below ~25 cm (blind there). The
head can't look there either. Mitigation if needed later: a look back with the head before a long reverse (the gaze
scheduler could add it), or the vendor's ultrasonics (not ours to rely on today).

## The vendor smart mode in reverse: unknown

- The fake models the smart mode's hold/slowdown only for forward commands (`fake_vendor._smart`: `vx > 0`). Nothing
  in our vendor notes says mode 2 checks behind (`vendor_assets_thor_1212.md`: the guarded navigation's pedestrian
  critic looks ±90° *ahead*).
- On the robot it *does* move backwards by itself, so its MPPI plans reverses. Whether it would refuse to back into
  something is unmeasured.
- **Plan a robot measurement** (test R2 below) before relying on it. Our rear watch and trail rule do not assume it.

## Twin scenes (smooth_twin)

- `follow_walk_in`: it follows 2 m, the person turns and walks back at it (0.45 m/s, waits 0.7 m short of the base as
  a person does).
- `follow_walk_in_box`: the same, with a 0.5 m box put down 0.45 m behind the base while it follows. The rear watch must
  hold the reverse.
- `follow_guided_back`: led 3 m in, then walked back 2.5 m.
- `follow_dead_end`: it follows into a 0.95 m nook. The person leaves through a gap in its left wall and walks back
  outside. It can't turn in the nook: it backs out, turns, follows.

## Robot test plan (12-18)

1. **R1 give way, open floor.** Lead it 2 m forward, turn, walk slowly at it and stop 0.8 m from the bumper. Expect it
   to back 0.15 m/s along its trail, face you, stop when you stop at ≥ 1.0 m, and never back beyond the trail. Ticks:
   state `giving way`, held 'rear' / 'trail'.
2. **R2 vendor behind (measurement).** With a 0.5 m soft box 0.6 m behind the rear edge, our rear watch on, give way.
   Record whether the base slows before our watch stops it (the vendor checking behind) and the stop's gap. Then the
   same with a 10 cm box 0.3 m behind the rear edge *before* the follow starts (off its trail; the LiDAR doesn't see
   it there): give way must stop after the 0.10 m off-trail step, short of the box.
3. **R3 boxed in.** Recreate run d (between the wall and the box), walk out of its view to the side behind. Expect
   "can't turn to face them here: backing out along the trail", ≤ 1.0 m back, then a turn and follow; or the planner's
   follow / its ask.
4. **R4 guided back.** Walk it back 2 m the way it came. Expect continuous backing at ≤ 0.15 m/s, stopping at the trail's
   end.
5. **Flag throughout:** `closest_uncommanded` (the vendor moving the base with no forward command of ours) and the
   self-initiated reverse speeds (run d: up to 0.26 m/s).
