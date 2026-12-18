# nav-gaze: the intent-driven head (12-18)

User, 12-18, after G0 and gaze-live on robot 1: *"Mimic how a human behaves: glance, find the person, figure out what
needs to be done -- move forward, backward, turn, move sideways -- then glance THERE and check the camera frame there.
If it wants to move forward: it sees me walking away, so it knows it needs to move forward, glances down, checks the
floor is clear, then starts moving forward, glances up, and tracks me."* And: *lowest common denominator* -- the head
camera and the LiDARs only (no wrist / hand cameras), so another robot can do the same.

Code: `roplay/runtime/navigation/nav_gaze.py` (`GazeScheduler(policy="intent")`, the default under
`ROPLAY_NAV_GAZE=1`; `ROPLAY_NAV_GAZE_POLICY=periodic` keeps the 12-17 schedule for comparison).

## What went wrong on 12-17 (robot 1, gaze-live, 60 s, the 12-17 periodic schedule)

From `data/robot/nav_1217/nav/20261218_104130_gaze-live/summary.json` (791 ticks), with the base's pose fitted from
the logged aim targets (it stood still: residual 0.0007 rad):

- **The head was down 53 % of the time** (22 floor looks): a floor look every ~2.7 s at a pretended 0.3 m/s cruise,
  and every 1.5 s because the "something low near the way" flag was on for 100 % of ticks -- the flag was the person's
  own legs (LiDAR watch / floor watch points within a metre of them).
- **The aim missed the person 46 % of the time.** A replay judge (the person's body 0.15-0.75 m inside the crouched
  camera's frustum) reproduces the robot: aimed 53.7 % of ticks; when aimed the head detector saw them 75.5 %, when not
  2.2 %. The misses were not the pitch: they were the yaw -- every floor look swung the head back to straight ahead
  (yaw 0) while the user walked at bearings up to 1.47 rad, and the 0.66 rad/s head never caught up before the next
  look.
- The person was within the head's reach (|bearing| < 1.22 + the 0.81 half-FOV) on 100 % of ticks: nothing was
  physically out of view.

## The behaviour

    look at the person (yaw leads their predicted spot by AIM_LEAD_S; a pitch that frames their feet and head)
      -> the drive / follow controller decides the next motion (its wanted speed and turn; a path's bearing ahead)
      -> if that motion would sweep floor not checked recently: GLANCE THERE
           * where: the strip the footprint will sweep -- along the arc the base drives now for ARC_S, then on along its
             tangent; leaning toward the person by up to FLOOR_YAW_OFF; only as far down as the first unchecked row
             needs (`pitch_for_near`), the drive pitch when nothing is checked
           * the base waits for it at a start (cap 0, at most START_WAIT_MAX, then STALE_V), slows (STALE_V) if
             already moving
           * done when the frames show the strip clear far enough (`good`), else on down to the drive pitch (DEEPEN_S)
      -> commit: the base moves as fast as the checked strip allows (speed_cap: the stopping zone inside it)
      -> look back at the person while it moves
      -> glance again only when the checked strip is about to run out under the motion (room_s <= lead), the path
         turns ahead, or something low is flagged near the way that isn't the person (once per FLAG_REFRACT_S)
    base still and not about to move -> no floor looks at all (FREE: on the person; the social glance may take over)

"About to move" is the controller's own want (`v_want > 0`), or -- the human part -- the person walking away
(> ANTICIPATE_V) within ANTICIPATE_GAP of the follow's resume gap: the start look goes before the controller asks, so
the start isn't delayed by it.

States (per tick): FREE (still, on the person) / UP (moving, on the person) / FLOOR (a glance: to floor, dwell,
deepen). Transitions: FREE -> FLOOR when a start needs a check; FREE/UP -> FLOOR when the checked strip runs out or a
flag / path turn; FLOOR -> UP when the check is good (or the base stopped); FLOOR -> deeper when a short look wasn't
enough; FLOOR -> UP after FLOOR_MAX_S with the next look forced deep.

Directions (the user's list): **forward** -- the strip ahead along the arc (above). **Turns** -- an arc turn is
forward motion on a curve (the corridor follows it); a turn on the spot sweeps the footprint's corners beside the base,
which the head camera can't see from there (its floor view starts 0.65 m ahead): that stays the LiDAR swept-turn
guard's (nav-follow2), as before; the head looks toward the new heading so the motion after the turn is checked.
**Backward** -- the head can't see behind: backing stays with the rear LiDAR watch (`back_off`), no gaze. **Sideways**
(the approach's strafe) -- not driven under gaze (follow and drive_path don't strafe); the approach keeps its own
watch.

## The safety argument

1. *What "checked" means is measured, not modelled.* `FloorFresh` marks, in the odometry frame, every 5 cm cell in
   the floor watch's region that a real depth frame showed (floor or a low thing) -- the same frames the floor watch
   turns into obstacle points. A cell seen within FRESH_S (4.5 s) is "checked": anything low in it is in the floor
   watch's memory (FLOOR_MEMORY_S 5 s; with the head turned the memory is replaced only where a frame saw the floor:
   `FloorWatch.replace_seen`). Depth holes count as unchecked (ROW_FRAC 1.0): they slow, never hide.
2. *The motion never outruns the check.* Every velocity loop's forward speed is capped (`real_nav._cap`) so the
   footprint's front + the watch's stopping distance + one frame's lag stays inside the checked strip along the arc it
   drives. A start onto unchecked floor waits for the look (at most START_WAIT_MAX); a moving base whose strip ran out
   creeps at STALE_V (user 12-17: slow down, not stop) with the LiDAR watch on.
3. *What the head can't see is excused exactly as the floor watch has always excused it, no more:* the drive pitch's
   blind zone (< 0.645 m, seen further out on the way in) and the cells beyond the floor watch's region (the LiDAR's).
   The arc is followed for ARC_S 0.7 m >= the stopping zone at the ceiling (0.66 m), so the speed cap's test is on the
   real swept arc; beyond it (only used to time the next look) the tangent.
4. *Nothing else changes:* the LiDAR watch, the floor watch's stop, the 0.3 m/s ceiling, the person gaps, the turn
   guard, the rear watch run as before. The scheduler only decides where the head looks and, through 2, lowers speed.

Rejected: **the person's own walked trail as evidence of clear floor** -- a walker steps over or around a 20 cm box or
a cable and their feet cover ~0.3 m of a 0.76 m strip; a person walking somewhere says nothing about the floor the base
will sweep. Not used.

Not done: a longer floor-watch reach (each look would commit the base further); needs the floor watch's clear-floor
false-point bar re-measured at 2-2.5 m first.

## Bars (honest ones)

- **Unseen low obstacles in the stopping zone: 0** (twin; the bar never moves).
- **Person tracked (head or LiDAR torso) >= 95 %** of ticks.
- **Head camera sees the person >= 70 % of ticks while they are within the head's reach.** Not 90 %: on robot 1 the
  head detector itself finds a person who is in frame only ~75 % of frames (the 12-17 log: 75.5 % when aimed, crouched
  stance, 1-2 m), so 90 % is out of reach for any aim; the gap is detection, not gaze.
- Head limits: 0.66 rad/s, 3.4 rad/s^2 (the maker's).
- Follow quality unchanged vs the fixed head (twin: following / holding / searching shares, the gap when the person
  stands, the start delay after they move: a human-like 0.5-1 s is fine).

## Numbers

See the commit message / report for the twin table and the 12-17 log replays (`/tmp` scripts: replay of the gaze-live
log through each policy with a shadow follow controller; replay of follow 094357's drive).
