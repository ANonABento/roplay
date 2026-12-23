# Through a normal door (nav-doorway, 12-17)

User, 12-17: "get that number down -- right now it wouldn't fit through a narrow gap; goal: get it through a normal
door" and "if I put a box inside the playing field, it basically gets stuck". Approved: lowering our margins. Any
vendor config change: the user's call (proposed below, nothing changed).

**Short answer.** Our own margins were never what stops the robot at a door: the vendor's smart velocity mode (mode 2,
the one all our velocity loops drive in) checks a whole-body sphere model inflated ~0.13-0.16 m beyond the chassis
on every side, so to it the 0.66 m base is ~0.92-0.98 m wide and ~0.35-0.40 m longer in front -- wider than any
normal door. Lowering HOLD_GAP / SIDE_MARGIN alone changes nothing there. So behind `ROPLAY_NAV_TIGHT=1` the drive
now does a **squeeze**: where our sensors show a passage our own envelope fits through but the vendor's doesn't, it
stops, switches the vendor to its **plain mode** (0, no vendor collision check -- the mode our final approach already
uses), crawls through at <= 0.1 m/s with OUR watch as the stop (speed-scaled hold gap 0.10 m, side margin 3 cm,
squared up and centred on the gap), and switches back to the smart mode once clear. Off (default): today's behaviour,
bit for bit.

## 1. The numbers

| what | value | where from |
|---|---|---|
| our footprint (watch.FOOTPRINT) | front 0.40, back 0.39, sides 0.33 -> **0.66 m wide**, 0.79 m long | matches the vendor's `morphic.polygon_footprint` (+-0.32 x 1.05 = +-0.336) in `g02/robot_node.yaml`; its plain `footprint:` key is narrower (+-0.293), the wheels sit at y +-0.218 (r 0.07). **To measure on the robot: the widest point incl. the arms in the carry pose** (elbows / hands must stay inside +-0.33, or the squeeze's side margin is eaten) |
| a normal door | **0.80 m clear** assumed (ADA 32-in clear opening; a 34-36 in leaf), and **0.76 m** (a 32-in leaf's ~30 in clear) as the narrow case | the robot leaves 7 cm / 5 cm a side |
| smooth.HOLD_GAP (smart mode) | 0.45 m (unchanged) | vendor hold 0.35-0.40 + 5 cm |
| smooth.TIGHT_HOLD_GAP (squeeze) | **0.096 m** = gap_for(0.04) | below |
| watch.SIDE_MARGIN | 0.05 (smart) / **0.03 squeezing** (SQUEEZE_SIDE): swept strip 0.72 m | |
| watch stop band | stopping_distance (0.08 m at 0.1 m/s) / **tight_stopping_distance** squeezing (0.075 m at 0.1 m/s, 0.23 at 0.3) | below |
| squeeze speed | **<= 0.10 m/s** forward, <= 0.05 m/s sideways (centring), <= 0.2 rad/s squaring up | |

### The stop physics (why 0.10 m is enough at crawl speed)

Two robot stops: 12-15 velmode B (killed sender, 0.36 m/s -> rolled 0.19 m) and 12-17 brake 093738 (our watch's zero at
0.187 m/s -> 0.065 m). Fitting `d = v * L + v^2 / (2 a)` to both: **a = 0.48 m/s^2, L = 0.15 s** (command latency:
DDS, the vendor controller, its ramp). (The fake's 0.55 m/s^2 and watch.DECEL 0.5 agree on a; the default watch has
no latency term -- at 0.3 m/s its 5 cm STOP_MARGIN is all eaten by that 0.15 s; noted, unchanged by default.)

`gap(v) = TIGHT_BASE 0.05 + SENSE_ERR 0.03 + v * (LAT_SENSE 0.2 + L 0.15) + v^2 / (2 * 0.48)`

| v (m/s) | 0 | 0.04 (MIN_V) | 0.10 | 0.20 | 0.30 |
|---|---|---|---|---|---|
| gap(v) (m) | 0.080 | 0.096 | 0.125 | 0.191 | 0.279 |
| HOLD_K taper's distance for v (TIGHT) | 0.096 | 0.146 | 0.221 | 0.346 | 0.471 |

LAT_SENSE = CONFIRM 2 sweeps of the 10 Hz Mid-360; SENSE_ERR = its 2 cm range sigma + the quantile spread. The taper
(v = 0.8 (d - gap)) always leaves more than gap(v), so the hold, not the watch, is what normally stops a squeeze; the
watch's tight band (0.075 m at 0.1 m/s) is the backstop for something that appears (a foot).

Side: at <= 0.1 m/s the lateral error sources are the LiDAR (2 cm), the pose (3 mm) and the heading (squared up to
< 2 deg: 1.4 cm over the 0.79 m body); 3 cm a side covers them with the centring on. A 0.76 m door leaves +-2 cm of
centring tolerance at that margin, a 0.80 m one +-4 cm.

## 2. Why the vendor holds us: what's in its config

Read-only copy of the Thor's nav params (not committed). Robot 1 runs config `g02` (quark.yaml -> `g02/app3.yaml` ->
`app_device.yaml` -> `robot_node.yaml`, with `bin/g02/robot.yaml`'s runtime override: `urdf_type`/`end_model` from the
robot, `whole_body_status_provider: quark_isw_cart_node` = live arm joints).

| vendor mode (`request_chassis_control`) | controller (`bt_tree/remote_control.xml`) | collision check |
|---|---|---|
| 0 plain | `RemoteController` (`remote_controller.yaml`) | **`enable_collision_check: false`** |
| 1 position | `RemoteControllerPos` | false |
| 2 smart (ours) | `RemoteControllerSmart` (`remote_controller_smart.yaml`): `is_smart_ctrl`, MPPI `MPPIControllerRC` | **true, `enable_3d: true`**, prediction 2.0 s, ttc_warn 1.0 s, ttc_stop 0.1 s |
| 3 spin / 4 VR | RemoteController / RemoteControllerVR | false / (VR) |

There is **no mode with the check on and smaller distances**: the distances are not per-mode parameters, they come from
the shared `collision_checker` (`common/app.yaml`: costmap_node's inflation layer + the robot's sphere model):

- `g02/robot_node.yaml` `sphere_decomposition`: base_link spheres (max r 0.4) **inflated 0.16 m**
  (`link_to_inflation_radius.base_link: 0.16`), arm links 4/5/7 by 0.05/0.10/0.10, each hand a **0.16 m custom sphere**
  + 0.05; `collision_chassis_only` commented out (false: the arms count, at their live pose). With `enable_3d: true` this
  model is what the smart mode checks -> ~0.13-0.16 m beyond the chassis sides (the base inflation) and ~0.35-0.40 m
  ahead of its front (the measured hold; base inflation + the carried hands' spheres out front).
- the obstacles: both LiDARs, everything 0.06-2.0 m high (`point_cloud_filter_server` RangeFilter), 3 cm voxels, a 5 m
  local costmap (`local_costmap.yaml`) with `inflation_radius 0.85`, `cost_scaling_factor 10`; the MPPI cost critic
  (critical_cost 300, collision_cost 1e6, consider_footprint) slows and steers away from that cost: the 12-17 wiggle.
- `normal_navi`'s planners (navfn on `filtered_costmap`, same inflation) and its goal check use the same model: the
  12-15 "No valid path" 0.57 m from the table edge (the front reach ~0.75-0.80 m from base_link).

So in mode 2 a 0.80 m door can't be passed whatever we do; the twin reproduces it (`door80_straight`, tight off:
blocked, the vendor dithering at the door). The side envelope's exact width is a **GUESS** from the config (twin:
SMART_SIDE_GUESS 0.13; our trigger uses VENDOR_SIDE 0.16, generous on purpose: too wide only means a squeeze where
mode 2 might have passed). Now computed from the sphere config: VENDOR_SIDE 0.15 (§6).

## 3. Options and the recommendation

**(a) Squeeze in the plain mode (built, recommended).** Mode 0 is already ours (arrive's final approach); the vendor
check is dropped only (i) at <= 0.1 m/s, (ii) where our LiDARs + the head depth floor watch see a passage our swept
strip clears SQUEEZE_PASS (0.6 m) ahead or to the leg's end, (iii) for as long as the vendor's envelope is touched (+
0.5 s clear, with 3 cm exit slack against flapping). Everywhere else the smart mode stays on: the vendor's check stays
the second layer for normal driving. Costs: two mode switches per door (each = zero, cancel the remote-control task,
request the other mode; the vendor accepts a mode only from idle -- 12-17 brake run: "nav task not idle ... remote
control"). On the robot cancel_task blocked 0.45-0.9 s (12-15), so expect ~1-2 s per switch, a short pause before and
after the door.

Safety argument for (a): in the squeeze our watch alone stops the base. At 0.1 m/s the physical stop needs 0.045 m
(0.2 s sensing + 0.15 s latency + 1 cm braking) and the tight band asks 0.075 m (3 cm beyond); the hold gap keeps
0.096 m to anything in the bare strip. What our watch doesn't cover that the vendor's does: things 0.6-2.0 m high
(our band is 0.05-0.6: a table top, a shelf at arm height) and the arms' live pose. Doors have neither (the lintel
is ~2.0 m); the squeeze only starts with arms_ok (the carry pose: preflight), and the floor watch covers low things
the LiDARs miss. A person stepping in: at 0.1 m/s the robot stops within 4.5 cm; the vendor's own TTC stop at the
same speed would be similar (ttc_stop 0.1 s = 1 cm).

**(b) A vendor param change (user + AgiBot decide; not done).** Exact keys, all in the Thor's nav share
(`~/app/bin/navigation/share/bringup/params/`), navigation restart needed, lost on a vendor update:

| key | now | proposed | effect | side effects |
|---|---|---|---|---|
| `g02/robot_node.yaml` `sphere_decomposition.link_to_inflation_radius.base_link` | 0.16 | 0.04 | vendor envelope ~4 cm a side: a 0.80 m door passes in mode 2 | **every** vendor check (normal_navi, relative_move, the planners' goal check) runs 12 cm closer to things at the vendor's 0.7 m/s |
| `common/remote_controller_smart.yaml` `enable_3d` | true | false | the smart mode checks the 2-D polygon footprint (+5 %) instead of the spheres | arms no longer checked in mode 2; unknown how the 2-D check thresholds the inflation cost (may still hold at a jamb) |
| `g02/robot_node.yaml` `collision_chassis_only` | (false) | true | arms/hands out of every check | the hands' 0.21 m spheres were the front reach: the hold ahead shrinks, the sides barely |
| `common/local_costmap.yaml` `inflation_layer.inflation_radius` | 0.85 | 0.45 | less MPPI slow-down / steering near things (less wiggle) | changes the smart mode's paths; no effect on the hard check |

Even with (b) the 0.45 m HOLD_GAP would still have to follow the new hold (measured again). (b) is the cleaner
long-term fix but changes the vendor's safety layer for everything; (a) changes nothing outside our squeezes.

**(c) Other.** normal_navi through doors: same model (no). relative_move (mode-less, al_ilqr_odom
`enable_collision_check: true`): same checker. Spin mode 3: no check either, but turns only. Asking AgiBot for a
per-mode inflation (a `collision_inflation` on RemoteControllerSmart): worth asking alongside (b).

**Recommendation: (a) now, robot-tested behind the flag; ask AgiBot about (b)'s first row for later.**

## 4. What was built (all behind ROPLAY_NAV_TIGHT=1; off = today)

- `smooth.py`: the physics (`gap_for`, `tight_stopping_distance`, A_MEAS / LAT_CMD / ...), `TIGHT_HOLD_GAP`, `cap_at`,
  and the policy `Squeeze` (vendor_narrow, passage / `line_up` = the smallest turn (<= 20 deg, the side it already
  turns first) and sidestep (<= 12 cm) after which our strip is clear for the whole body to pass (0.6 m + its 0.79 m
  length), `centre_offset`, `lateral_room`, exit hysteresis). drive_path's time limit grows by the squeeze's time.
- `watch.py`: `ObstacleWatch.side_margin` / `.stop_band` per instance (defaults = the module's; a squeeze sets 3 cm and
  the tight band and puts them back).
- `real_nav.py`: `_squeeze_tick` / `_squeeze_switch` / `_squeeze_mode` / `_squeeze_points` in `_drive_smart`
  (drive_path: go_to by path, explore) and `_replan_loop` (go_around, follow by the planner). Squeezing: forward
  capped at 0.1 and tapered to 0.096 m, the watch along the real motion (vy included), squared up on the spot first
  (`align_wz`), the path's heading trims off (they fought the squaring, twin 30 deg), centring vy, held short of a jamb
  it may still sidestep. The robot's own returns (nav-follow2's `turn_guard.SelfMask`) are left out of the policy's
  points (a hanging cable beside the base would otherwise read as a narrowing forever). Plain mode refused: back to
  the smart mode, no more squeezes that drive (= today's hold). Ticks log `squeeze` (wants / plain); events
  `squeezes N`; budget `squeeze_switch_ms`.
- Not wired: `_follow_smart` (FollowController; nav-follow2's lane). The same 6 lines would go there; the planned
  follow (`ROPLAY_NAV_REPLAN=1`) already has it.
- `fake_vendor.py`: `smart_side` (the smart mode's envelope, default 0 = as before; `SMART_SIDE_GUESS` 0.13),
  `vendor_gap()`; `vendor_nav.PLAIN_MODE`.
- `smooth_twin.py`: the doorway scenes (`doorway_scenes()`), `passed` / `squeezes` metrics, `SMOOTH_TWIN_SMART_SIDE`.

## 5. Twin results

`python -m roplay.runtime.navigation.smooth_twin --seeds 2 --workers 3` on the merged code (g2-runtime 62803b5),
OFF = flag unset, ON = `ROPLAY_NAV_TIGHT=1`. Door / box / corridor scenes model the vendor envelope (SMART_SIDE_GUESS
0.13 m a side); the older scenes keep the bare-footprint vendor as before. min clear = the least footprint-to-obstacle
distance (truth), over both seeds; passed = seeds whose base got through; t = mean s.

| scene | OFF: status, passed, min clear, t, dither s | ON: status, passed, min clear, t, squeezes |
|---|---|---|
| door80_straight (0.80 m door) | blocked x2, 0/2, 0.40, 12 s, dither 3.8 s | **done x2, 2/2, 0.070**, 23 s, 1 |
| door80_30deg | blocked x2, 0/2, 0.29 | **done x2, 2/2, 0.038**, 27 s, 1 |
| door80_around (go_around) | blocked x2, 0/2, 0.27, dither 7.9 s | **done x2, 2/2, 0.035**, 32 s, 1-2 |
| door76_straight (0.76 m) | blocked x2, 0/2, 0.41, dither 4.7 s | **done x2, 2/2, 0.050**, 23 s, 1 |
| door76_30deg | blocked x2, 0/2, 0.29 | **done x2, 2/2, 0.037**, 26 s, 1 |
| door76_around (go_around) | blocked x2, 0/2, 0.30, dither 28 s | done 1 / blocked 1, 1/2, 0.038, 65 s (the replanning core's own DRIVE_INFLATE 0.34 on 5 cm cells barely routes a 0.76 m door) |
| box_pass15 (box 15 cm beside) | done x2, 0.150, 11 s | done x2, 0.150, 24 s (squeezed: VENDOR_SIDE 0.16 > 15 cm -- slower, see below) |
| box_pass20 | done x2, 0.200, 11 s | done x2, 0.200, 11 s, no squeeze |
| corridor90 (0.9 m, 1.8 m long) | blocked x2, 0/2, 0.23, dither 6.8 s | **done x2, 2/2, 0.118**, 31 s, 1 |
| **contacts, all 32 scenes x 2 seeds** | 0 | **0** |

Wiggle: the vendor's dither is gone in every squeeze (0.0-0.04 s vs 3.8-28 s OFF); steering reversals 0.7-1.0 /s
straight, 2.9-4.5 /s on the angled and go-around doors (squaring up + centring).

Older scenes (regressions): unchanged within noise (status, min clear, dither) for box_ahead, person_in and every
follow* scene (FollowController isn't wired; the planned follows squeezed 0-1 times, min clear same or within 2 cm).
Differences: `table_end` ON now **done** (a table 0.25 m past the path's end: reached, min clear 0.27, was blocked at
0.45); `doorway` (0.9 m, no envelope) done x2 (OFF 1 of 2), min clear 0.035 vs 0.068; `around_box` (its goal puts the
front 0.0 m from the room wall: unreachable) ON creeps toward the wall and ends on the 90 s scene limit instead of
"blocked" at 64 s (min clear 0.049 vs 0.16, no contact) -- the replanning core's "no progress" rule reads the slow
creep as progress: a slower verdict, to fix with the core's owner if it matters.

Costs seen: a squeeze crawls at 0.1 m/s (a 0.80 door from 0.6 m before to clear behind: ~15 s), plus two mode switches
(twin 50-95 ms each; robot expected 1-2 s). VENDOR_SIDE 0.16 also squeezes a box 15 cm beside the way that the
modelled vendor would pass (now VENDOR_SIDE 0.15, computed: §6).

### The robot's 12-17 "box in the playing field" (follow 20261218_125611, watchrec selfmask_r1c)

Replayed the recorded LiDARs at the logged ticks (`watchrec` aligned to the ticks' odometry): every one of the 100
held ticks (watch 60, hold gap 40) was held by **a thing in the strip, not the person and not the cable** (dropping
the tether box changed no strip distance: the cable stayed behind the robot). The bare gap to it: 5/50/95 % =
0.08 / 0.27 / 0.94 m. With the tight numbers: only 9/100 of those ticks are inside the 0.096 m squeeze hold gap (in
the other 91 the hold gap alone would have let it crawl on toward the box), and in **14/100 `line_up` found a way
past for the whole body** (a turn <= 20 deg and/or a sidestep <= 12 cm leaving 3 cm a side, clear 1.4 m on: t = 3, 10
and 52-60 s). Most of the time the box sat across the strip with the person 1-2 m beyond, so no straight squeeze
exists: going round it is a planning job (follow_avoid / the replanning core, nav-follow2's lane), not a margin one.
The margins remove the 0.45 m stop-short (the robot can get within ~0.10 m before it has to plan) and the vendor's
dither; they don't by themselves walk it round a box in its path. Note the follow loop itself (`_follow_smart`) isn't wired yet; the planned follow is.

## 6. Robot test: one run

`ROPLAY_NAV_TIGHT=1 python scripts/nav_robot.py doorway --dist 3 --width 0.80 --supervised` (supervised, e-stop in hand,
console page open, arms in the carry pose). Set up a gap from two boxes, or use the real door, ~1.5 m straight ahead;
tape-measure its clear width at 0.3 m height and pass it as `--width`. The stage drives drive_path 3 m straight through.
Pass lines:
- the drive finished `done`;
- at least one squeeze (plain mode in, smart mode out);
- mode switch p95 < 2000 ms;
- the body strip's least side room >= 0;
- the operator types `ok`: nothing touched, and it stopped short of the **foot** someone put into the gap during the
  crawl (that's the foot test, folded into the same run).

The summary logs the events, the switch ms, the side room, the holds inside the squeeze and every tick (`squeeze`,
`held`, `ahead`). Rehearsed on the fake: 4/4 PASS, switches 108-112 ms, side room 0.026 m for 0.80 m.
Next: the same with `--width 0.76`, then a real door.

R0 and R2 are no longer robot tests:
- R0 (widest point) comes from the twin model's FK of the carry pose: the elbows (arm_*_link4, 1.0-1.2 m up) are at
  +-0.344 m, the chassis +-0.318 m, the front 0.382 m. CARRY_HALF_WIDTH 0.344 sets the squeeze's body strip:
  BODY_SIDE = 0.344 - 0.33 + 0.03 = 0.044 beyond the footprint, a 0.748 m strip. That leaves 2.6 cm a side in a 0.80 m
  door and 0.6 cm in a 0.76 m one.
- R2 (the vendor's side envelope) is computed from its sphere config: chassis 0.318 + base_link inflation 0.16 = 0.478,
  so VENDOR_SIDE = 0.15 past our 0.33. The elbows (0.344 + 0.05) and the hands (0.21 + 0.21) are inside that. The
  front hold the vendor really shows (0.35-0.40) is more than the spheres give (0.14), so the sides may also hold
  wider than computed. That's covered: a stall in the smart mode (StallWatch) with a way through for us starts the
  squeeze too.

## 7. Full-height check and the replanning core (coordinator, 12-17)

- The squeeze switches the vendor's 3-D whole-body check off, so the squeeze itself now looks at the **whole height**.
  Its points are the LiDARs' full band 0.05-1.8 m: smooth.BODY_BAND = explore.OBST_BAND (base top plus the carried
  arms; the robot's crouched top is 1.5-1.6 m), the robot's own box removed, the floor watch's low points, and nav-
  follow2's SelfMask. On top of that, its width is the carry-pose envelope (BODY_SIDE).
- A table top, counter or shelf edge over the strip therefore blocks the squeeze's entry, because line_up finds no
  way through. If it shows up during a squeeze, the base is held: body_gap is checked against the tight hold gap and
  tapered to it.
- The head depth only adds the low band (the floor watch); the Mid-360s see well above 0.6 m. The arms' actual pose is
  enforced by the carry-pose preflight (arms_ok), whose envelope is CARRY_HALF_WIDTH.
- go_around starts no squeeze within 1.0 m of its goal (SQUEEZE_GOAL_KEEP). A squeeze creeping inside the old 0.45 m
  hold gap is reported to the replanning core as held, so its ladder runs as before.
- around_box still reaches the twin's 90 s cut-off, but now only because crawling past its box took ~30 s: at the end
  it is held 0.36 m from the wall and the core's ladder (wait, mark, ask 30 s) runs as before. It doesn't creep anymore.

### Twin after the full-height check (v3: ON with 1 seed; OFF = the earlier 2-seed run, new scenes 1 seed)

| scene | OFF | ON |
|---|---|---|
| door80_straight | blocked | **done, min clear 0.070**, 23 s |
| door80_30deg | blocked | **done, 0.054**, 28 s |
| door80_around | blocked | **done, 0.041**, 64 s |
| door76_straight | blocked | **done, 0.050**, 23 s |
| door76_30deg | blocked | blocked, 0.206 (the 0.748 m body strip can't square up into 0.76 m from 30 deg: 0.6 cm a side) |
| door76_around | blocked | not through (90 s cut-off), 0.066 |
| corridor90 | blocked | **done, 0.120** |
| box_pass15 / box_pass20 | done 0.15 / 0.20 | done 0.15 (squeezed, 24 s) / 0.20 (no squeeze, 11 s) |
| **table_across** (a 0.72 m top across the way, no legs) | blocked 0.38 | **blocked 0.39, no squeeze** |
| **table_over_side** (a top overhanging the strip by 3 cm) | blocked | done, 0.054: line_up stepped it out from under first; the strip never under the top |
| **shelf_over_side** (a 1.0 m shelf edge over the strip by 5 cm) | blocked | done, 0.055: the same |
| table_beside7 (a top 7 cm beside) | blocked | done, 0.070 |
| older scenes | -- | all within noise of OFF; table_end done (0.27); around_box ends on the 90 s cut-off (held 0.36 m from the wall, ladder running) |
| **contacts (35 scenes)** | 0 | **0** |

