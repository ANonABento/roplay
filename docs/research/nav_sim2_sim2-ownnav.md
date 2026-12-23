# Our own planner on a fused 3-D map (sim2-ownnav, 12-22)

User, 12-22: "investigate the maker's planner, but rip it out and make our own if we can't adjust it -- rather have our
own that's fully customizable than constantly work around theirs"; "combine both stereo camera and LiDAR to form a 3D
map for the decision maker and path planner, constantly during movement". No robot today: everything below is code
reading, the 12-17 recordings and the MuJoCo bench. Branch `sim2-ownnav` (from g2-runtime d15fdaf6). Robot behaviour
changes nothing by default: the new go_to is behind `ROPLAY_NAV_OWN=1` (off).

Labels: **M-robot** measured on the robot (cited), **M-rec** measured here on the robot's recordings, **M-sim** measured
in our bench (as good as the fake vendor and the twin), **DOC** vendor files / GDK docs we hold, **GUESS**.

## 1. The vendor's planner: what we can adjust, what we can't

Sources: `docs/research/nav_doorway.md` §2 (read-only copy of the Thor's nav params), `nav_simbench.md` §11,
`vendor_assets_thor_1212.md` §9, `agibot_self_answers_1208.md`, `docs/g2_robot.md` (11-28 base runs), `vendor_nav.py`,
`nav_backing.md`.

### 1.1 Adjustable

| knob | where | today | how to change | cost |
|---|---|---|---|---|
| collision padding round the base (every vendor check: normal_navi's path + goal, relative_move, smart mode) | `~/app/bin/navigation/share/bringup/params/g02/robot_node.yaml` `sphere_decomposition.link_to_inflation_radius.base_link` | 0.16 m (DOC) | yaml + **restart** | all vendor checks move together; bench §11.2: 0.04 gave 4-8 contacts / 48 gotos (vendor spins), M-sim |
| arms in the check | same file, `collision_chassis_only` | off (arms count) | yaml + restart | the hands' spheres were the front reach |
| normal_navi top speed | `common/mppi_controller_omni.yaml` vx 0.7 / vy 0.5 / wz 1.0 | DOC | yaml + restart | one number for every goal (no per-goal speed) |
| smart mode 3-D check, look-ahead | `common/remote_controller_smart.yaml` `enable_3d`, prediction 2.0 s, ttc_warn 1.0, ttc_stop 0.1 | DOC | yaml + restart | 2-D check: arms unchecked in mode 2 |
| costmap shaping | `common/local_costmap.yaml` inflation 0.85, cost scaling 10; RangeFilter 0.06-2.0 m; 3 cm voxels | DOC | yaml + restart | MPPI slow-down / wiggle near things only, no hard limit |
| collision wait | stabilization controller `collision_max_wait_time_ms` 5000 | DOC (11-28 log) | yaml + restart | the 5 s hold before "collision wait time exceeded" |
| goal spins | behaviour tree `common/spin_to_goal*.yaml` | DOC (names only) | unknown: whether the BT steps can be removed is an AgiBot question | most contacts in §11 were these turns |
| vendor mode per drive | GDK `request_chassis_control(0 plain / 2 smart / 3 spin / 4 VR)` | M-robot | **runtime**, only from idle (cancel 0.45-0.9 s, M-robot 12-15) | plain = no vendor check at all |

"Restart" = the nav params are read at start; we have never restarted `quark_navigation` alone (no known launcher),
so the verified way is a **full power cycle**; every edit is lost on a vendor update (navigation 1.2.26).

### 1.2 Not adjustable (GDK has no input for it)

- **No speed, path, tolerance or "no-spin" input to `normal_navi`**: a map pose in, the vendor's 0.7 m/s and its own
  turns out (DOC: NaviReq = target pose).
- **Refusals inside the padding**: "No valid path" for goals ~0.57 m from a table edge (M-robot 12-15); goal margin
  0.46 + inflation = 0.62 m.
- **Uncontrolled turns on the spot** at start / replan / goal, ±1.0 rad/s, nothing of ours checks them (M-sim §11,
  2.3-2.9 s of spin per goto).
- **Smart mode moves on its own**: reversed up to 0.26 m/s and crept 0.07 m/s forward with vx = 0 (M-robot 12-17,
  nav_backing); holds ~0.40 m short of anything ahead (M-robot); dithers at doors (twin 3.8-28 s).
- **"collision wait time exceeded"** stuck states that only a restart cleared (M-robot 11-28), a cancel that sits ~1
  min in state 6 (12-08), relative_move overshooting 4-6 cm (11-28).
- **Guarded (pedestrian) navigation** exists in the task service, not in the GDK (needs `target_track_id`).

### 1.3 Every workaround we carry today

arrive.py stand-off (0.62 m) + our plain-mode final approach + LiDAR dock; `_depart` (back out of a stand spot before
normal_navi's first turn); "No valid path" → `standoff_for` from our LiDAR; goto2 (planned drive, lead-in, envelope cap,
held-by-the-place, go-round); goto3 (pre-turn + hybrid legs, off); the squeeze (`ROPLAY_NAV_TIGHT`: plain-mode crawl
through doors, 2 mode switches per door); `smooth` HOLD_GAP 0.45 + StallWatch + WzFilter (the smart mode's hold and
dither); `vendor_pad` (mirrors the vendor's inflation in our numbers); `ROPLAY_NAV_PLAIN`; our watch's latency band
sized for the vendor's 0.7 (`ROPLAY_NAV_NAVI_VX`); overspeed stop; `BLOCKED` = ask, never retry; `_wait_terminal` after
every cancel; `closest_uncommanded` in follow scoring (the vendor's own creeping); the fake vendor itself (a guess of
all of the above).

### 1.4 Verdict

Planning and control can't be adjusted per goal at run time; every knob is a yaml + power cycle that moves all vendor
checks at once. We already drive our own velocity loops everywhere except normal_navi's legs (follow, explore,
go_around, approach, squeeze, back_off). **Recommendation: take planning and control over; keep the vendor's
localisation, SLAM and map** (and its plain velocity mode as the actuator). §11 showed the plain mode with our layer is
as safe as today in the bench (M-sim).

### 1.5 Read-only files to copy from the Thor next time (to confirm the above)

`~/app/bin/navigation/share/bringup/params/` (all of `common/` and `g02/`, incl. `spin_to_goal*.yaml`,
`mppi_controller_omni*.yaml`, `remote_controller*.yaml`, `local_costmap.yaml`, the stabilization controller's yaml),
`.../bt_tree/*.xml` (`navigation.xml`, `remote_control.xml`), `~/app/bin/g02/robot.yaml`, `config/g02/quark/quark.yaml`
/ `app3.yaml` / `app_device.yaml`, how `quark_navigation` is launched (`systemctl list-units | grep -i quark`,
`ls ~/app/bin/*.sh`, its supervisor's config: the restart-alone question), one `quark_navigation.log.INFO.*` around a
normal_navi with a goal turn, and a GDK `help(g.Pnc)` dump (any newer NaviReq fields: speed, tolerance).

## 2. Design

### 2.1 Rolling local 3-D map (`roplay/runtime/navigation/local_map3d.py`)

5 cm voxels, 8 m window round the base, 0-2.0 m, per voxel an integer hit count (+1 hit, -1 ray passing, 0..4) and the
last hit's time. Occupied = count ≥ 2 and hit within 30 s (rays clear what is in view; time only clears what is out of
view). Fed every frame from both Mid-360s (z over the floor, the mount as ray origin) and the head depth (lifted by the
head FK, **levelled by the floor it shows** with floor_watch's fit, near-range < 0.5 m and the robot's box dropped,
obstacle only above 5 cm + 0.8 cm/m² r², ≤ 3 m). Self boxes: 0.44 × 0.38 m below 0.6 m, 0.44 × 0.40 m above (the
realistic LiDAR's self-hits on the arms boxed the start in; a learned self-mask is the proper fix). No carving within 0.5 s of a hit (glass, 1.2 cm tripod legs:
sim2-world's contacts). Outputs: occupancy per band (BASE 0.05-0.60 m, ARM 0.60-1.80 m), "seen free" floor (a floor
return, a low ray, or the base standing there, ≤ 30 s), resampling onto the planner's grid.

What it adds over today: the smart-mode watch keeps 0.05-0.60 m; the replanning core's costmap already squashes the
LiDARs' 0.05-1.80 m into one 2-D layer. New are the head depth in 3-D (overhangs and low boxes in one map), separate
bands (the base and the carry-pose arms get their own clearance), seen-free floor from every sensor, and persistence
across legs (what the way in saw, the way out knows).

**nvblox?** nvblox (C++/CUDA, TSDF/ESDF) is supported on Jetson Thor through Isaac ROS 4.x (ROS 2 Jazzy containers,
JetPack 7.1); `nvblox_torch` ships pip wheels for **x86_64 only** (v0.0.10, May 2026: cu12/cu13), so aarch64 means a
source build. For an 8 m × 2 m window at 5 cm it is more than we need and brings ROS / a container and another GPU
tenant next to the Edge-LLM (the tracker's p90 already triples under it, pp7). **Recommendation: the numpy map now;
port its insert to torch-CUDA (the same arithmetic) only if the Thor's 3 cores can't carry it.** Cost: the insert alone
1.3-2.2 ms p50 per LiDAR sweep or head frame on a Mac core (M-rec, §3.1), ~0.05 core at 2 × 10 Hz + 10 Hz; the whole
feed inside the bench's loop (scan_to_base, the floor fit, 3 inserts) 19-23 ms p50 / 30-45 ms p95 per tick on the Mac
and the Spark (M-sim). Not yet timed on the Thor (EST: 1.5-2x the Mac).

### 2.2 Global: a cost-to-go field (`own_planner.plan`)

Dijkstra from the goal over the window (the replanning core's live costmap: LiDAR 0.05-1.8 m + the floor watch + the
static layer when given; plus the 3-D map's bands). The base's centre may stand where the low band is > 0.37 m away and
the high band > 0.374 m (the carry-pose elbows 0.344 m + 3 cm). A soft cost keeps to the middle of gaps. A field, not
a path: wherever the base ends up, the next step knows the way. 3-10 ms per plan (M-sim, Spark), every 0.5 s. The
vendor map's occupancy is not read through the GDK today (only its metadata): a static layer from the map files
(`simbench_room1` reads map4's PNG) is the next step for routes longer than the 8 m window.

### 2.3 Local: a small MPPI (`own_planner.Controller`)

64 rollouts + 12 fixed / pure-pursuit candidates, 1.5 s at 0.1 s, each starting with the command already sent for the
measured 0.15 s latency, braking at the measured 0.5 m/s². Cost: cost-to-go at the end, the footprint rectangle against
the low band and the arms' rectangle against the high band at every step (touch = dropped), clearance, **speed by
clearance** (the stopping distance with latency: 0.08 m/s with 5 cm to spare, 0.3 at ~0.25 m), heading to the field's
way on, unseen floor (nav-lowbox's rule as a cost), reversing (≤ 0.15 m/s; free after 1 s standing still: backing out
of a nose-in). Near the goal a go-to-point regulator. 5 ms per step on a Mac core.

### 2.4 How the behaviours use it (designed; only go_to built)

- **go_to / arrive / dock** (built, `own_goto.py`): our leg to a lead-in 0.45 m straight back from the place (where the
  base can still turn), then the existing aim + plain-mode final approach + LiDAR dock. No stand-off, no normal_navi.
- **follow**: the same step with the goal = the person's track at the follow gap (keep-out disc round them), re-planned
  at 2 Hz; the MPPI's speed-by-clearance replaces the hold gap.
- **give way**: the MPPI with reversing allowed only over seen-free floor (the map's evidence, not just the trail).
- **doors**: the field threads a 0.80 m door with no mode switch in the plain mode (unit test; 0.70 m is refused).

### 2.5 Safety

The MPPI only proposes. The velocity loop (`_replan_loop`) is unchanged and remains the last line: the gate, the stop
word, the dead-man, the TwistLink watchdog, our forward and rear LiDAR + floor watches, the turn guard, the seen-sweep
rule, overspeed. When our watch holds, the step asks only for turns / reverses and marks what held it in the planner's
costmap, so the two agree.

## 3. Results

### 3.1 The 3-D map on the robot's 12-17 recordings (`scripts/local_map3d_replay.py`, M-rec)

10 watchrec runs (head depth + both LiDARs, follow / give-way / box, 25 m driven), fed at the nav run's ticks with
its odometry (`results/nav_simbench/sim2-ownnav/map3d_real.json`). Two maps: fused, and LiDAR-only.

| run | m | insert ms p50 / p95 LiDAR, depth | overhang cols ≤ 2.5 m (p50) | table top held 3-D / 2-D band | under the base: fused / LiDAR-only | depth-only cols later driven (ticks) |
|---|---|---|---|---|---|---|
| follow1217 | 0 | 2.2/2.4, 2.2/2.4 | 713 | – | 0 / 0 of 149 | – |
| follow1217b | 3.7 | 2.2/2.5, 2.1/2.4 | 689 | 0.41 / 0.20 | 0 / 0 of 172 | 0 |
| follow1217c | 1.3 | 1.8/2.1, 1.9/2.1 | 398 | – | 0 / 0 of 43 | 0 |
| follow1217gaze | 3.8 | 1.9/2.2, 1.9/2.2 | 768 | 0.42 / 0.21 | 0 / 0 of 164 | 158 (69) |
| follow1217d | 3.2 | 1.9/2.2, 1.8/2.1 | 686 | – | 0 / 0 of 159 | 28 (14) |
| giveway_r1 | 0.9 | 1.9/2.1, 1.9/2.1 | 755 | – | 0 / 0 of 157 | 1 (1) |
| giveway_r1b | 2.5 | 1.7/2.1, 1.6/2.1 | 691 | – | 0 / 0 of 153 | 10 (7) |
| selfmask_r1c | 1.9 | 1.5/1.7, 1.5/1.9 | 639 | 0.44 / 0.21 | 0 / 0 of 146 | 6 (6) |
| clear_r1b | 3.2 | 1.6/1.9, 1.5/1.7 | 638 | – | 0 / 0 of 136 | 0 |
| behind_r1b | 2.6 | 1.4/1.6, 1.3/1.6 | 616 | – | 0 / 0 of 104 | 0 |

- **What the 2-D watch misses:** 400-770 columns within 2.5 m are occupied at 0.60-1.80 m with nothing below (table
  tops, the ping pong table's top, shelf edges, people's upper bodies over legs). The ping pong table's top is held over
  41-44 % of its area (its near part: the far part is seen at grazing angles) against 20-21 % in the 0.05-0.60 m band
  (its legs and frame).
- **No phantoms under the robot:** 0 ticks in all 10 runs where the fused map held anything in the base band where the
  base was standing (before `mark_driven` cleared it). Before two fixes it was not so: without levelling the depth by
  its floor, 2 514 depth-only columns were later driven over in giveway_r1b and 1 312 in clear_r1b (a head pitch
  error lifting the floor past 5 cm at 1.2 m); without `mark_driven`, the LiDAR-only map had 41 / 136 ticks with
  stale returns under the base (its blind ring).
- **"Later driven" depth-only columns** (an upper bound, not phantoms): what remains is at 0.65-0.90 m (the table top
  the base passed under, real) and at 0.05 m 0.9-1.3 m from the tracked person (their feet, moved). Flying pixels
  (removed by the eyes' filters before the lift) and points < 0.5 m from the camera were the other early sources.

### 3.2 Our go_to vs today's in the bench (M-sim; only as good as the fake vendor)

`scripts/nav_simbench.py --full --tasks goto --kinds office:2,cafe:2,lobby:2,warehouse:2,proc2:2,procthor2:2 --proc 3
--procthor 3 --no-real --speedup 1.0`, Spark, 1 worker each, realistic sensors (g2-runtime 1fe564ef);
`results/nav_simbench/sim2-ownnav/goto_ab_spark.json`. today = defaults; own = `ROPLAY_NAV_OWN=1` + plain mode.

| run | gotos paired | today: ok / robot contacts / run-overs | own: ok / robot contacts / run-overs | own statuses |
|---|---|---|---|---|
| final self boxes (stopped after 5 of 18 jobs) | 15 | 3 / 0 / 0 | **0** / 0 / 0 | failed 9, blocked 2, unseen 4 |
| first self boxes | 27 | 9 / 0 / 0 | **1** / 1 / 1 | failed 15, blocked 5, done 1, unseen 6 |
| today, all 18 jobs | 54 | 13 / 10 / – | – | blocked 28, done 13, unseen 13 |

Single rooms on the Mac at 1x for comparison: proc 0 (ideal sensors) own 2/2 driven gotos done, 0 contacts, after the
fixes below; office 0 (ideal) own 2/3 vs today 2/3; office 0 (realistic, final code) own 1/3.

**Gate: not passed. ROPLAY_NAV_OWN stays off; not for the robot.** Why own fails (from the runs' events):
1. **Time-outs** ("not there after 30-40 s"): the leg's limit is 3 s/m + 18 s, our crawl near things (0.08-0.1 m/s
   by speed-by-clearance and the squeeze watch) and the Spark's load (other agents' jobs: watchdog stalls 24-77 per
   goto at 2x) eat it. Today's normal_navi is the fake's own 0.7 m/s and doesn't care about our tick.
2. **"No way to the place on the map"**: the start or the lead-in boxed in by the map: first the robot's own
   arms (realistic LiDAR self-hits at |y| 0.34-0.38, fixed by the wider self boxes), then still unexplained cases with
   nothing within 0.6 m of the base (a lead-in inside furniture / outside the 8 m window -- needs the vendor map as a
   static layer).
3. **Our watch holds at jambs and faces** (`held by our watch 0.2 m`, 10 s → blocked) while the MPPI wants on: the
   watch checks a straight strip, the MPPI drives an arc; marking what held it helps (office conveyor) but not at
   doors. Doors (`scripts/own_nav_doors.py`, ideal sensors, 10 doors 0.75-0.85 m): today 0/10, own 0/10, 0 contacts
   either -- both held at the jamb by our watch.

Contacts: own had 1 robot contact (a low box during a turn, procthor 4 table, first self boxes) in 27; today 0 in
those 27, 10 over all 54 (sim2-realism's turn-in-place run-overs, the glass). Too few paired runs to call either way.

### 3.3 Tests

`tests/test_local_map3d.py` (15: hits/carving, table top in the arm band only, a person who walks off, decay, depth
floor noise and a 4° head pitch error without phantoms, a 15 cm box kept, seen-free, driven cells, recentre, pose,
self box, glass/thin legs with the carve grace) and `tests/test_own_planner.py` (7: speed cap, open floor, a table top
driven round not under, an 0.80 m door passed and an 0.70 m one refused, a wall across, backing out of a nose-in, plan
time): 22 pass. `scripts/lint.sh` ok, `import_edges` ok. `quick_test.sh` on the nav files: 4 failures on the loaded Mac
(drive_path overspeed / timing tests in test_explore, test_nav_arrive, test_nav_smooth); 3 pass alone, the
test_explore one passes 1 of 2 alone -- timing flakes on a busy host, not this change (flag off = one env read).

## 4. What next (in order)

1. **Make the watch and the planner agree**: check the watch along the MPPI's commanded arc (goto2.arc_fn exists),
   and square up before a passage (the squeeze's line_up) -- the door / jamb holds.
2. **The vendor map as a static layer** (map files, as simbench_room1 reads them): routes past the 8 m window, no
   boxed-in lead-ins.
3. **A learned self-mask** in the map (turn_guard.SelfMask's idea) instead of wider boxes.
4. **Leg time limit by the speed the clearance allows**, not 3 s/m; time the whole step on the Thor (3 cores).
5. Then follow / give-way on the same step (§2.4), and the bench gate again with ≥ 50 paired gotos per variant.

What is a guess: every own_planner weight (marked GUESS), the vendor's door / hold / spin model in the fake, the head
depth noise ranges; the sim2-world / sim2-realism sensor models are published ranges, not robot measurements.
