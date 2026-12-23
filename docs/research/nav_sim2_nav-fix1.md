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

## Numbers (lock-step; paired, same host)

**follow_to_table, Mac, test_v1 seeds 20000-20009 x pproom / pproom_wide x 3 repeats (60).** Base = the old stage 2
(eyes + go_to, `ROPLAY_PP_SPOT=0`, no trail) on the same bench (walker route fixed). New = `ROPLAY_FOLLOW_TRAIL=1` +
take_spot. Rows: `mac_pp_rows.json`.

| bucket | follow ok | table <= 10 cm | stage 2 ok | success | runs w/ contact (follow / stage 2) |
|---|---|---|---|---|---|
| pproom (door) base -> new | 0 -> 18 /30 | 19 -> 30 | 0 -> 15 | **0 -> 9** | 0 / 3 -> 2 / 0 |
| pproom_wide base -> new | 14 -> 27 /30 | 10 -> 30 | 0 -> 21 | **0 -> 19** | 0 / 3 -> 0 / 2 |
| all | 14 -> 45 | 29 -> 60 | 0 -> 36 | **0 -> 28 /60** | 0 / 6 -> 2 / 2 |

- Table read: 60/60 within 10 cm (fit + net + seen-through), was 29/60.
- Stage-2 failures left (24): 17 "held 0.0x m from the table top: not going on blind" (the keep-out stops our own
  drive; safe, not done), 7 "something stayed in the way" (our watch, person / wall near the start).
- Contacts left: stage 2, pproom_wide 20005 x2 (bumper at the top, 0.10 m/s, then an arm on the net) -- in go_to's
  final approach after our path; follow, pproom 20050 x2 (an arm on the door wall in follow's back-out / planner
  handover inside the doorway). Hard bar still fails for follow_to_table on the Mac: 4 runs of 60.

**test_v1 (309 jobs x 1), Spark, base = g2-runtime 2e/12-22 vs branch with ALL three flags on**
(`spark_compare_base_vs_flags.txt`; `nav_simcard compare` -> **gate FAIL**):

| bucket | base -> flags |
|---|---|
| all success | 0.278 -> 0.301 |
| contacts / run-overs | 58 -> 46 / **16 -> 5** |
| goto contacts / run-overs | 52 -> 46 / 16 -> 5 |
| follow contacts / following | 3 -> 0 / 0.41 -> 0.62 (all) |
| follow_to_table success / contacts | 0/20 -> 5/20 / 2 -> 0 |
| **phantom stops /50 m** | **1.3 -> 7.0** (follow 2.4 -> 19.3, giveway 0 -> 25.6, doorway/tight 19 -> 31, goto 0.8 -> 1.6) |
| worse sub-buckets | clutter=mid goto contacts 13 -> 21, run-overs 0 -> 3; dark=low/high contacts up; giveway success 0.46 -> 0.37 |

Reading: the phantom stops come with people moving (follow / give-way) -- most likely WATCH_ACCUM's 0.4 s of old
person points (a person who walked on still stands in the strip); NAVI_TURN's version here is the floor-watch-only
one (the first, LiDAR-band one stopped 369 of 1197 goto turns: false holds, fixed before this run). Two more paired runs on the same host and jobs:
- **Defaults (all flags off) vs base: gate PASS** (no bucket worse; only follow_to_table moves: contacts 2 -> 1,
  following 0.23 -> 0.43). `spark_compare_base_vs_defaults.txt`. This is the branch as it would merge.
- **NAVI_TURN + TRAIL (no ACCUM) vs base: gate FAIL**, but the phantoms are gone (all 1.3 -> ~1.4; goto 0.80 -> 0.53;
  follow 2.4 -> 4.4): **WATCH_ACCUM was the phantom source**. Totals: success 0.278 -> 0.295, contacts 58 -> 45,
  run-overs 16 -> 9, follow contacts 3 -> 0, follow_to_table 0/20 -> 7/20 with 0 contacts. Fails on sub-buckets:
  clutter=mid goto contacts 13 -> 22 / run-overs 0 -> 4, dark=low goto contacts 16 -> 26 / run-overs 3 -> 7, follow
  wiggles (clutter=low 0.75 -> 1.69 /m). One repeat each: contacts move between scenes when a turn is stopped; needs
  repeats >= 3 and a look at those rows before any flip. `spark_compare_base_vs_turn_trail.txt`. Host note: follow_to_table succeeded 5/20 on the Spark vs 28/60 on the Mac (same code): the
coordinator's warning about hosts holds.

**Fix after merge (pp-spot rehearsal failing on pproom 3):** our own drives round the table ran with the squeeze on,
and its plain mode drives straight on the heading its line_up chose for a "passage" (w = 0), not along our path:
beside the table it turned to -1.71 rad instead of the path's -2.33 and crawled at the top until the keep-out
stopped it 4 cm off. The squeeze is now off for pp_spot's drives (the keep-out unchanged). Rehearsals pproom 3 /
pproom 0 near / no room: 3/3 runs pass; the 8-job bench subset (seeds 20001/03/04/08, both rooms): stage 2 5/8 -> 8/8,
0 contacts (the squeeze was behind most "held by the top" stops too).

## Defaults I propose to flip
- None by default. For tomorrow's demo run only: `ROPLAY_FOLLOW_TRAIL=1` (follow through the door and round the
  table; PP2 on the robot first) and the new `pp-spot` stage.
- `ROPLAY_NAV_NAVI_TURN=1`: promising (run-overs 16 -> 9) but its gate fails on sub-buckets; keep off.
- `ROPLAY_NAV_WATCH_ACCUM=1`: keep off (phantom stops x5 around people). A fix: accumulate only points that stay put
  (static over the window), or leave thin legs to sim2-ownnav's map.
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
