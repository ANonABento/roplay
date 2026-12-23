# nav sim round 12-22, nav-fix1: follow me to the ping pong table, take my spot (+ low boxes, thin legs)

Branch `nav-fix1` (g2-runtime merged in: sim2-infra lock-step + sim2-infra2). Robot-path changes are behind
default-off flags or in new code only the new `pp-spot` stage runs. Evidence: `results/nav_simbench/nav-fix1/`.

## What changed

**Take your spot at the ping pong table** (new, `roplay/runtime/navigation/pp_spot*.py`, `table_fit.py`):
- `table_fit`: the ITTF rectangle fitted to head-depth evidence over several looks: top cells (0.76 m, nothing above),
  **seen-through cells** (a ray ending under the top crossed its height there: no table), the **net** line (its
  middle). Score = top in − 2·seen-through in + 3·net on the middle line, every heading; `sure()` needs both slide
  spreads ≤ 10 cm and no rival heading within 3 %. Single-look table_eyes.pingpong_table was 0.6–1.6 m / 90° off from
  beside or end-on; the fit on the same views (pproom 0, 54 views): 50 sure, **0 sure-and-wrong** (all ≤ 2.1 cm, ≤ 1°).
- `pp_spot.take_spot`: 5 yaws × 2 pitches → fit; unsure → turn square to it and look again → a vantage (driven by our
  own plan) → refuse ("I can't make out the ping pong table"), never a guess. The person's end (track, or seen in the
  looks, or `--end near|far`) is theirs; setup_stand at the other end. Drive: a straight escape from beside the top,
  then **our own grid plan** (`pp_spot_plan`: what the looks saw standing, the top+net kept 0.70 m from the base
  centre, the person 0.8 m), drive_path with the squeeze and the **top keep-out** (abort when the arms/base footprint
  closes within 5 cm of the fitted top: it is above the 0.05–0.60 m LiDAR band), then go_to's final approach + dock.
  normal_navi alone only when no plan exists.
- `scripts/nav_robot.py pp-spot [--supervised] [--end near|far]`, rehearsal `--fake --pproom SEED` (bench room twin);
  three rehearsals added to the runbook test; runbook rows PP1/PP2 in docs/nav_robot_session.md.

**Follow along the person's trail** — `ROPLAY_FOLLOW_TRAIL=1` (off): `follow_trail.PersonTrail` pure pursuit
(0.5 m look-ahead) on the person's own track when it bends away from the straight line (else exactly as before);
FollowController.step(aim=) steers only; the squeeze (ROPLAY_NAV_TIGHT's code) is on with it; no go-round starts
mid-squeeze.

**Vendor turns checked** — `ROPLAY_NAV_NAVI_TURN=1` (off, `navi_turn.py`): during normal_navi, a measured turn
(|w| ≥ 0.25) whose swept area holds turn points (LiDAR band + floor memory) stops the task; the end turn near the goal
over floor without seen_sweep evidence becomes our own checked turn. (Why SEEN_SWEEP didn't cover it: it guards only
our velocity loops; the bench's run-overs at ±1 rad/s are normal_navi's own turns.)

**Watch over 0.4 s of sweeps** — `ROPLAY_NAV_WATCH_ACCUM=1` (off, `watch_accum.py`, a `obstacles=` hook in
`ObstacleWatch.update`): each new sweep once, motion-compensated on odometry, so 1.2 cm legs collect MIN_POINTS.

**Bench fixes** (`simbench_tasks_pp.py`): the walker no longer walks through the table's corner (pproom 9: 9 cm from
the top) or past the near end and back; the as-if-led start is clear of walls; follow contacts/body parts/min gap on
the row; stage 2 runs `take_spot` (`ROPLAY_PP_SPOT=0`: the old eyes + go_to, for A/B).

## Numbers (lock-step)

FILLED BELOW

## Defaults I propose to flip
- None yet. `ROPLAY_FOLLOW_TRAIL=1` for the follow-to-table demo only (with PP2 on the robot first).
  `ROPLAY_NAV_NAVI_TURN` / `ROPLAY_NAV_WATCH_ACCUM`: see the A/B — not before their false holds are fixed.
- `ROPLAY_PP_END_FIX`: not needed by pp-spot (it doesn't use pingpong_table); leave off.

## Guesses
FOOTPRINT_TOP arms 0.40 a side (sim2-realism body model); keep-out 5 cm; R_TOP / R_OBST / R_PERSON; look-ahead 0.5 m;
fit weights (FREE_W 2, NET_W 3, RIVAL 3 %); ACC_S 0.4 s; NAVI_TURN W_ON 0.25 rad/s.

## Open
- Item 3 (person gap 0.16 m with real bodies) not changed: in follow_to_table the min gap was ≥ 0.35 m; the 0.16–0.20
  cases are in the follow/give-way tasks and the bench doesn't log where the minimum happens — log that first.
- Glass: left to sim2-ownnav's fused map (glass-plane memory); dark low boxes: the floor watch already sees them in
  depth, the run-overs were the vendor's turns (NAVI_TURN).
- Follow with the trail: an arm touched the door wall in 2/60 (pproom 20050) during follow's back-out / planner handover
  in the doorway (existing code paths the squeeze now reaches).
- A robot left in a doorway with the person close in front can't make out the table (refuses, says so).
