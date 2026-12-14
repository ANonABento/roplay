# A truthful twin (Track C): research, findings, plan

Goal: when the twin says a grip holds, the robot's grip holds. Measured as agreement between the
twin's verdict and the robot's on every logged real try, and separately as **false successes**
(twin held, robot slipped), the error that lets the rehearsal approve bad grips. Target: >= 90 %
agreement, held-out tries included, false successes near 0.

## 1. Where the field is (2024-2026) and what we take

Written from what I know of the field; links are to the projects' own pages. Not re-verified on the
web in this pass.

| Area | State of the art | What we take |
|---|---|---|
| Engine | **MuJoCo 3.x** (soft convex contact, `solref`/`solimp`, elliptic cones, `impratio`; MJX on JAX and **MuJoCo Warp** for batched GPU sims). **Drake** hydroelastic contact (pressure-field patches; the best model of soft pads, CPU, slow). **Isaac Lab / PhysX 5** (GPU, rigid-body with patch friction, weaker on soft pads). **Genesis**, **ManiSkill3/SAPIEN** (fast GPU, PhysX contact). AgiBot's **Genie Sim** runs Isaac and MuJoCo-Warp backends on the same robot model. | **Stay on MuJoCo.** The twin, the planner, the rehearsal on the Thor and every test already run on it; it runs on the Mac, the Thor and the 5090. Soft pads can be approximated with `solref` timeconst + `solimp` width; Drake only if that proves too coarse. MuJoCo Warp later for big DR sweeps on the 5090. |
| Real-to-sim calibration | System ID from logged robot data: black-box search (CMA-ES, Bayesian optimisation; e.g. SimOpt, Chebotar et al. 2019; BayesSim, Ramos et al. 2019), differentiable-sim fitting (MJX gradients; noisy through contact), active exploration that picks the most informative experiment (**ASID**, Memmel et al. 2024). The vendor's own sysid overlays (Yang et al. 2026, arXiv 2611.15020, cited in `third_party/genie_sim_robot_model/robots/OVERLAYS.md`) fit joint armature / damping / friction from torque logs. | **Bench tests first** (each pins one parameter directly), then **CMA-ES** over the few left, scored on continuous signals (stall width, how far the item moved) rather than pass/fail. Differentiable fitting is overkill for ~10 parameters. ASID's idea, the cheapest experiment that splits the hypotheses, is how the bench below is chosen. |
| DR vs calibration | Current grasping work calibrates what is deterministic and randomises the rest (mass, placement error, friction spread), and reports a success *rate* per grip. | The twin gives "held in k/N variations". The rehearsal gates on that rate, not on one run. |
| Visual realism | Gaussian-splat / NeRF scenes from a phone scan (SplatSim 2024, Re3Sim 2025, RoboGSim): photoreal RGB with sim physics underneath. RGB-D noise models (range-squared noise, holes at edges and on dark or shiny items, colour/depth misalignment). | **Later, cheap version first:** `roplay/sim/sensors.py` already has range-squared depth noise and holes; set them from A0's numbers (~5 mm at 0.8-1.2 m, 2.4 cm colour-depth offset). Splats only if the eyes (A2) need photoreal RGB to be tested in the twin. |
| Vendor | `genie_sim_robot_model` ships the OmniPicker linkage and meshes (used), arm sysid overlays for crsB, and a sysid overlay for the *SwiftPicker* gripper, **none for the OmniPicker and nothing on contact**. | Contact is ours to measure. The crsB arm overlay is worth a look for "arm tracking under load". |

## 2. What the logs say (2026-12-01)

Robot logs from the Thor (`/data/roplay/a1/*.json` copied to `data/robot/thor_logs/`): 8 real tries
where the fingers closed on an item: 7 slipped, 1 held. Replayed in the twin through its own
planner and step close, from the robot's joints before each try, the grip pinned to the robot's
(`python -m roplay.sim.calib.replay`):

| twin | agreement | twin held, robot slipped |
|---|---|---|
| as it is | 1 / 6 (17 %) | 5 / 6 |

(The cube and sock tries don't replay yet: today's planner no longer offers the grip the robot ran.)

Findings, in the order they were checked:

1. **The pad collision shape is wrong.** The vendor's collision mesh per fingertip is one 79-vertex
   convex hull. In the twin the gap between the pads is narrowest ~20 mm behind the tip and widens
   on both sides: a pocket that traps whatever is squeezed. The CAD (visual) mesh opens toward the
   tip (10 deg at 75 mm, 6 deg at 60 mm, 22 deg fully open), close to the robot's measured splay
   (7 / 4 / 14 deg). Fix built: `GripContact(pad_mesh="cad")`, 16 convex parts per pad from the CAD
   mesh (CoACD, `roplay/sim/calib/pads.py`). Test: `test_cad_pads_open_toward_the_tip`.
2. **The twin's fingers close ~10x too fast**: 117 -> 58 mm in 0.05 s; the robot peaks near
   0.9 rad/s (gripper log 2026-11-28; ~0.5 s from open to 45 mm). Built: `grip_damping` (top speed
   ~ torque / damping).
3. **The cans and the cube ran the old "snap" close** (fingers open to the plan's width on the reach,
   then one command to 2 mm inside the item): the slow ramp landed at b6352f5, 2026-12-01 12:56 PST,
   after them. The replay now closes each try the way the robot did (`Try.close`).
4. **None of it flips the verdict.** With CAD pads, the robot's closing speed, pad friction 1.5 -> 0.6,
   and the item placed up to 20 mm deeper / shallower or 15 mm sideways from where the robot planned
   (the head camera's error is ~1 cm), the twin still holds every can.
5. **What the robot shows instead:** on every failure the first close step (64 mm on a 66 mm can)
   settled at 63 mm, so nothing was between the fingers by then. The item left during the reach or
   the first close, in well under a second, and nothing logs that moment. Same item, grip and close
   held once and slipped once (tries 120802 / 121407), so whatever it is varies from try to try.

So the missing piece is a mechanism, not a parameter value, and it needs to be *seen*. Fitting
friction to these 7 tries would only overfit.

## 3. Plan

### Robot bench (~30 min, gripper only; `scripts/sim_calib_bench.py` on the Thor)
The arm stays still. Each step is one command; logs go to `/data/roplay/calib/`.

1. **Free close** (`right free`): no item, open -> 90/75/60/45/30 mm, every reading timed. Gives the
   finger speed profile -> `grip_damping`, `grip_kp`.
2. **Stall vs depth**: a rigid item (the 75 mm cube, the full can) held lightly between the fingers
   at tape marks 5 / 15 / 25 mm behind the tips (`open --width`, then `close --width --mode ramp`,
   then `--mode snap` from fully open). Gives the stall width at each depth (pad geometry and
   compliance), and whether the item squeezes out at the tips (you feel it push).
3. **Pull-out**: after a ramp close on the full can and the cube, pull the item straight out along the
   fingers with a luggage scale; note the peak (`note --text`). Gives friction x grip force.
4. **Film three real failing picks** with a phone in slow-mo (240 fps), side-on to the hand: the
   empty can, the full can, the cube, with the same command the A1 tries used. Shows the mechanism:
   one finger flicking it, the palm pushing it on the approach, the tips sweeping it out, or it
   tipping over.

### Then in the twin
- Rerun the bench in the twin (same widths, depths, closes; `roplay/sim/calib/`) and fit with
  CMA-ES (`cma`): pad friction, pad softness (solref/solimp), finger stiffness, drive speed and
  torque, to the stall widths, pull forces and closing traces.
- Add whatever mechanism the video shows. If it's placement, the twin's verdict becomes a rate over
  the head camera's error. If it's dynamics (flick, sweep), it's those parameters.
- Re-score `roplay.sim.calib.replay` on every logged try. Hold out the tries made after the fit.
  The switch-over is a one-line default in `g2_model.py`, agreed with the arm session, with
  `tests/test_table_job.py` and `tests/test_a1.py` run before and after.

### Camera realism (after contact)
Set `sensors.py`'s depth noise from A0's measured errors and check the eyes on twin frames against
real ones of the same scene. Gaussian splats only if that isn't enough.

## Built so far
- `roplay/sim/g2_model.py`: `GripContact` (pad mesh, friction, softness, priority, drive torque /
  gain / damping, finger stiffness) and `use_grip_contact()`. The defaults are what the twin always
  had, so nothing else moves until the switch-over.
- `roplay/sim/calib/tries.py` (logged tries + the robot's joints before each), `replay.py` (pinned-grip
  replay, perception-offset option, agreement table), `pads.py` (CAD pads).
- `scripts/sim_calib_bench.py` (robot bench). `tests/test_sim_calib.py`.
- The twin's grip log goes to a temp dir per replay, so replays don't influence each other.

## 4. Robot bench, 2026-12-02 (results)
Gripper only, items held loosely by hand at marked depths (`/data/roplay/calib/`, copied to
`data/robot/thor_logs/calib/`). The user flagged that hand placement is approximate (+-5 mm).

| item | where (centre behind the tips) | close | robot |
|---|---|---|---|
| free close | - | snap | starts ~0.15 s after the command; halfway in 0.24-0.41 s; top 170-390 mm/s |
| cube 75 mm | at the tips (face 10 mm in) | ramp | squeezed out |
| cube | groove (face 25-30 mm in) | ramp | held, stalled 84.5 mm |
| cube | groove | snap | held, 77.1 mm: same force (effort pinned at 22.5), 7 mm more travel |
| empty can | front edge 25 mm in / centre 15 / 25 mm | ramp | squeezed out every time |
| empty can | against the palm (~33 mm) | ramp | held, 71.6 mm |
| full can | centre 15 mm | ramp | squeezed out |

What it means:
- **The finger shape decides it.** A round item is pinched along one line at its centre; where that
  line meets the curved pad decides squeeze-out. The robot holds a can only with its centre ~30 mm
  or more behind the tips. The planner puts it at ~27 mm (the replays measure it), right at the edge,
  and the head camera's ~1 cm error decides each try. That fits 1 held in 6.
- The slow ramp doesn't grip more gently; it only arrives more gently. The snap drives the fingers
  ~7 mm further into a rigid item at the same final force (and the drive holds there).
- The twin's speed: drive damping 4 N*m*s/rad matches the close times (60 mm: halfway 144 vs 149 ms).

Twin bench (`python -m roplay.sim.calib.bench`, 2 s): the twin as it is gets 3/8 (holds the cans the
robot squeezes out). `bench.BENCH_FIT` (CAD pads, pad friction 0.3, softer pads, real closing speed)
gets 8/8, fingers within ~5 mm (`tests/test_sim_calib.py`). Careful: the first 8/8 found by the grid
was fake (soft fingers bent round the can without stalling, can still in place); "held" now also
requires the item to touch both fingers, as the robot saw.

**Not done:** the fitted twin still holds the logged A1 cans the robot dropped (1/6 agreement), even
with the can 10 mm shallower than planned, a slippery table or friction 0.2. In a twin pick something
holds the can that doesn't on the robot or on the twin bench (the hand coming in from the side, the
can standing on the table). Next, in order:
1. Film 3 real can picks in slow-mo (side-on): settles what knocks the can out on a real pick.
2. Find what holds it in the twin pick: rerun the bench with the can standing on the table and the arm
   at the logged grasp pose (between the floating bench and the full replay).
3. Pull test with a luggage scale: checks friction 0.3 (low for rubber; the pads may be hard).
4. Then switch the default (with the arm session) and report the twin's grip verdict as a rate over
   the camera's placement error, not one placement.

## 5. Why the twin pick still holds the can (2026-12-02, twin only)
Re-scored after the arm-damping change (arm kv moved into the joint controller): replay unchanged,
1/6 with the twin as it is and with `BENCH_FIT`. The bench fit itself drops to 7/8 (the empty can
at 25 mm now holds): it was on a knife-edge.

Traced one twin pick (`20261201_121727`, empty can, snap): the planner opens the fingers to item +
30 mm on the reach (the robot did too, before b6352f5), so nothing touches the can on the way in;
the can ends with its centre **22.5 mm** behind the tips, and the twin holds it through the lift.

Then the squeeze-out depth itself, on the twin bench (empty can, centre depth 10-37 mm, `BENCH_FIT`
with pad friction 0.15 / 0.3 / 0.6 x finger linkage stiffness 0.004 / 0.01 / 0.02 s):

| | squeezed out when the centre is less than ... behind the tips |
|---|---|
| robot (bench, ramp) | between 25 and 33 mm |
| twin, ramp | **17-19 mm, whatever the pad friction or finger stiffness** |
| twin, snap | inverted: holds shallow items, flings deep ones out (up to 0.3 m) |

So the twin's fingers trap a round item ~10 mm shallower than the real ones, and no contact
parameter moves that: it is the shape the item meets (pad profile, and/or how the real fingertips
splay under load). That alone explains the replays (twin holds at 22.5 mm, robot drops below ~30).
The snap inversion is a second fault (the floating bench item with a near-free "hand" and/or the
linkage's sweep while closing from fully open); the A1 cans all ran the snap.

What would settle it is a measurement, not a fit (added to robot-day step 6):
1. **Tip splay under load:** the cube in the groove, ramp close to the stall; a phone photo straight
   down the fingers, loaded and unloaded. If the tips open several degrees under load, the twin needs
   a compliant fingertip, not stiffer or slipperier pads.
2. **Can depth sweep, both closes:** empty and full can, centre 20 / 25 / 30 / 33 mm behind the tips
   (tape marks), ramp and snap: the squeeze-out depth to ~3 mm, and whether snap differs.
3. **Forward sweep:** fingertip position along the approach axis at full open vs closed on the can
   (ruler against the palm): how far the tips travel forward while closing.
4. The pull test and slow-mo picks as before.

In the twin meanwhile: a compliant-tip option in `GripContact` (a hinge at the pad with a stiffness)
so that the fit has a parameter that can move the squeeze-out depth; and the floating bench's
"hand" damping checked against the snap inversion.

**Fingertip geometry levers tried (same day, twin bench on the 5090).** `GripContact` gained
`tip_stiffness` / `tip_damping` / `tip_rest`, which add a sprung hinge at each fingertip's knuckle
(default off, so the built model is unchanged). Empty can, ramp, centre depth 10-40 mm:

| fingertip | holds the can (centre this far behind the tips) |
|---|---|
| rigid (as built) | 19-34 mm |
| sprung, 50 / 20 / 10 / 5 / 2 N*m/rad | 19-34 mm (22-34 from 10 down); 1 N*m/rad holds nothing |
| rest angle -0.10 rad (tips closer) | 10-34 mm |
| rest angle +0.05 / +0.10 rad (splayed) | 19-34 / ~22-31 mm, patchy; +0.15 holds nothing |

- Neither lever moves the shallow edge from ~19 mm to the robot's 25-33 mm. The CAD pads form a
  notch: the gap is narrowest ~15 mm behind the tips (57 mm vs 66 mm at the tip and 60 mm at 30 mm,
  at a 60 mm command), and the twin's shallow edge sits just behind that notch.
- The bench also "lost" cans at 37-40 mm (pushed 60-70 mm out). That is an artifact, not a finding:
  the empty can (radius 33 mm) touches the palm at ~33 mm centre depth (section 4), so deeper
  placements start inside the palm. The bench should refuse depths past the palm.
- Bench caveat: "held" needs the last settle to land more than `CONTACT_LAG_M` wide of the command.
  At the margin this flips (31 mm: pinched, moved 5 mm, scored as out), so single-depth verdicts
  are +/-1 step noisy. Read the band, not one cell.

So the twin-only levers are exhausted: the pad shape (or a depth bias in how the robot's depth
was estimated) has to come from the robot-day bench (step 6), not from a fit.

**Caveat for anyone using the twin's grip verdicts (rehearsal picks, A3 twin grips, grip-scorer
A/Bs) until the step-6 refit:** on round items (cans, bottles, cups, pipes) the twin's hold/drop
edge is ~10 mm shallower than the robot's (twin holds from ~19 mm centre depth, the robot from
25-33 mm). So a twin "held" with the item centre less than ~30 mm behind the tips is optimistic,
and the depth uncertainty is +-10 mm on top of the head camera's ~1 cm placement error. Treat
those verdicts as "unknown", not "held". Deep round grasps (centre >= 30 mm, near the palm) agree. Flat
faces (boxes, the cube) have no squeeze-out wedge and agree on the bench fit, but weren't checked
on the twin's default contact settings.

## 6. Robot-day step 6 protocol (gripper bench, ~45 min, runnable by anyone)
Goal: the numbers the twin can't get by fitting: where the real pads squeeze a round item out, how
the tips move under load, and how far they sweep forward. Gripper only; the arm never moves.

**Setup.** Robot on, arm in a comfortable pose with the right hand pointing forward and horizontal,
dead-man armed as usual. On the Thor: `cd ~/roplay_src && source ~/app/env.sh ~/app`. All commands
are `python3 scripts/sim_calib_bench.py right <action> ...`; every close writes
`/data/roplay/calib/bench_<time>_<label>.json`, every `note` a `note_<time>_<label>.json`.
Hold items lightly by hand (or on a thin box at the right height) so the gripper, not your hand,
decides. Before each close: `open --width <item width>` (ramp) or `open` (snap, fully open).

**Items** (the same physical ones as on 12-02; weigh and measure each, write it in a note
`note --label items --text "..."`):
- empty can 66 mm, full can 66 mm (0.37 kg), the 75 mm cube.

**Depth marks.** "Depth" = how far the item's *centre* is behind the fingertips. Put tape on the
outside of one finger at 15 / 20 / 25 / 30 mm behind the tip. Mark the can's centre line on its
top with a pen and line it up with the tape (the front edge is then depth - 33 mm behind the tips,
i.e. it sticks out in front of the tips at every depth below 33 mm). The can
touches the palm at ~33 mm; that is the deepest possible ("palm").

**Tests** (labels as shown; `<m>` = ramp or snap; 2 repeats each, `_r1` / `_r2`):
1. Can depth sweep, empty can then full can, depths 15, 20, 25, 30, palm, both closes:
   `close --width 0.066 --mode <m> --label emptycan_c<d>_<m>_r<k>`. After each close, before
   opening: `note --label <same> --text "held|out; moved <n> mm; <anything seen>"`. "out" = the
   item was pushed forward out of the fingers. (20 closes per can.)
2. Cube: at the tips (face 10 mm in), groove (face 25-30 mm in), both closes. (8 closes.)
3. Tip splay: cube in the groove, ramp close to the stall. Phone photo straight down onto the
   fingers (from above, lens over the gap), then `open --width 0.075` and the same photo unloaded.
   Same for the full can at palm depth. Save as `splay_<item>_{loaded,free}.jpg` next to the logs.
4. Forward sweep: no item. Ruler held against the palm along the fingers. `open`, read where the tips
   are; `close --width 0.066 --mode ramp --label sweep_66`, read again; same at 0.030. Note both
   readings (`note --label sweep_66 --text "open tips at X mm, closed at Y mm"`).
5. Pull-out: full can at palm depth and cube in the groove, ramp close, then pull the item straight
   out along the fingers with a luggage scale: `note --text "pull <kg> peak"`. 3 pulls each.
6. Slow-mo (240 fps, side-on to the hand) of 3 real A1 picks that fail (empty can, full can, cube),
   same commands the A1 tries used. Not a bench command: a normal pick, filmed.

**After.** Copy everything off the Thor:
`scp -i ~/.ssh/id_ed25519_personal agi@10.42.1.101:/data/roplay/calib/* data/robot/thor_logs/calib/`
(and the photos/videos into the same folder).

**Refit in the twin** (Mac or the 5090, ~1 h):
1. Add one `Case` per tested placement to `CASES` in `roplay/sim/calib/bench.py` (label, item,
   depth, mode, the robot's stall width from the log or `None` if it squeezed out). The bench depth
   is the centre depth in metres; for the cube it is face depth - 37.5 mm, as the existing cases.
2. `python -m roplay.sim.calib.bench` prints twin vs robot per case. Read the *band* (where the twin
   starts holding), not single cells: verdicts within one step of the stall margin flip.
3. Fit the pad shape first, from the splay photos and the squeeze-out depth: if the tips splay
   under load, `GripContact.tip_stiffness`; if not, `tip_rest` (the pads' resting angle) or a
   corrected pad profile in `roplay/sim/calib/pads.py`. Then friction from the pull test
   (pull force / (2 x grip force)), then drive speed from the free-close trace (already fitted:
   `grip_damping` 4).
4. Pass: the twin's squeeze-out depth within 3 mm of the robot's for both cans and both closes;
   stall widths within 2 mm; `tests/test_sim_calib.py` updated with the new cases.
5. Re-score the logged picks: `python -m roplay.sim.calib.replay` with the fitted options (target
   >= 90 % agreement), then switch the default `GripContact` in `g2_model.py` together with the arm
   session, running `tests/test_table_job.py` and `tests/test_a1.py` before and after. Remove the
   +-10 mm caveat above when the pass holds.


## 7. Solver, pad shape and item mass as suspects (2026-12-03, twin only)
Three untested suspects for the twin's grip optimism, A/B'd in the twin: the no-slip solver pass
(`noslip_iterations` 10), `impratio` 10 / elliptic cone, the pad shape (hull / cad) and the item
mass (as logged / eyes' 0.05 kg / empty 0.015 / full 0.37). `GripContact` gained
`noslip_iterations`, `impratio`, `cone` (None = as built, so the built model is unchanged; test
`test_solver_settings_are_per_run`). New scorer: `python -m roplay.sim.calib.agreement [--base fit]
[--noslip 0 --impratio 1 --pads cad --mass 0.015]` prints the empty-can depth sweep (edge, creep
while held), the robot bench's 8 cases and the 6-can replay (agreement, false successes).

Grid: contact base {as built (pad mu 1.5), `BENCH_FIT`} x pads {hull, cad} x noslip {10, 0} x
impratio {10, 1} x cone {elliptic, pyramidal} x mass {4} (128 replays, 192 bench sweeps; ~1.5 h on
the Mac, 3 workers). Then noslip {0, 1} x impratio {1, 3, 10} on `BENCH_FIT`.

**Read the replay with care.** The robot held 1 of the 6 cans, so a twin that drops everything
scores 5/6. And the twin is deterministic per grip: 3 tries ran `side25@+35`, 3 ran `side10`, and
the robot held one `side10` try and dropped two, so 5/6 is the best any twin setting can score
(4/6 without guessing which side10 try held). "Robot bench" (8 cases, 3 held: cube in the groove x2,
empty can at the palm) is the positive control: a twin that drops those is just slippery.

Replay (logged masses), agreement / false successes / false drops of 6, and the robot bench:

| contact | pads | noslip | impratio | cone | replay | robot bench | twin verdicts (111028 114939 115850 120802 **121407** 121727) |
|---|---|---|---|---|---|---|---|
| as built | hull | 10 | 10 | ell | 1 / 5 / 0 | 3/8 | H H H H H H |
| as built | any | 10 | 1 | any | 1 / 5 / 0 | 3/8 | H H H H H H |
| as built | any | 0 | 10 | ell | 1 / 5 / 0 | 3/8 | H H H H H H |
| as built | hull | 0 | 1 | ell | 4 / 2 / 0 | 4/8 | . . H H H . |
| as built | hull | 0 | 1 | pyr | 5 / 0 / 1 | 5/8, drops 2 of 3 robot holds | all . |
| fit | hull | 10 | any | pyr | 5 / 0 / 1 | 4-5/8, drops all 3 robot holds | all . |
| fit | cad | 10 | 10 | ell (`BENCH_FIT`) | 1 / 5 / 0 | 7/8 | H H H H H H |
| fit | cad | 0 | 10 | ell | 1 / 5 / 0 | 6/8 | H H H H H H |
| fit | cad | 0 | 3 | ell | 3 / 3 / 0 | 8/8 | . . H H H H |
| fit | cad | 0 | 1 | ell | **4 / 2 / 0** | **8/8** | . . . H H H |
| fit | cad | 1 | 1 | ell | 1 / 5 / 0 | 7/8 | H H H H H H |

Empty-can depth sweep (ramp, 1 mm steps 10-33 mm; first depth that holds; robot 25-33 mm):

| contact, pads | noslip 10, impratio 10 | noslip 10, imp 1 | noslip 0, imp 10 | noslip 0, imp 1 |
|---|---|---|---|---|
| as built, hull or cad | 10 (holds all) | 10 | 10 | 15 |
| fit, hull | 14 | 14 | 15 | holds nothing |
| fit, cad | 18 | 18 | 18 | 20 (patchy to 28) |

Item mass (fit, cad, noslip 10): no replay verdict changes at any mass (1/5/0 for logged, 0.05,
0.015 and 0.37). On the gravity-free bench a heavier can is held shallower (full can from 12-17 mm,
empty from 18; robot squeezed the full can out at 15). Mass only moves replay verdicts once the
no-slip pass is off (fit, cad, noslip 0, imp 1: logged 4/2/0, 0.05 kg 4/2/0, 0.015 kg 3/2/1,
0.37 kg 4/2/0). The eyes' 0.05 kg default is not the source of the optimism.

What the no-slip-off fix costs: the item's drift while held, gravity on, on the bench (fingers
stalled on it, ramp close), mm/s:

| fit, cad | full can, centre 30 mm | cube in the groove (robot: holds firmly) |
|---|---|---|
| noslip 10, imp 10 (`BENCH_FIT`) | ~0.1 (1.1 mm in 10 s, then stops) | 0.06 |
| noslip 1, imp 1 | 0.47 | 0.20 |
| noslip 0, imp 10 | 0.5 | 0.24 |
| noslip 0, imp 3 | 1.0 | 0.56 |
| noslip 0, imp 1 | **2.1** (17 mm in 10 s, still going) | **1.2** (13 mm in 10 s) |
| as built + noslip 0, imp 1 | 2-4 | drops the cube within 5 s |

What it means:
- **Suspect 1 (solver) is the only one that moves the replay**, and only with all of it off: noslip
  0 *and* impratio 1, on the bench-fit contact with CAD pads: false successes 5/6 -> 2/6, agreement
  1/6 -> 4/6 (near the 5/6 ceiling), robot bench 8/8. One no-slip iteration, or impratio 10, puts
  every verdict back to "held". The pyramidal cone just makes the fit contact drop everything.
- **But the gain is creep, not the robot's mechanism.** False successes fall exactly as the held
  creep rises (impratio 10 -> 3 -> 1: 0.5 -> 1.0 -> 2.1 mm/s on a full can), and with the gripper
  stalled on a cube in the groove, which the robot holds firmly, the item slides 13 mm in 10 s. The
  twin drops the side25 cans at the lift by sliding them out slowly; the robot lost them within the
  first close step. A carry of a few seconds would then drop grasps the robot keeps. And the
  verdict splits by grip, not by try (side25 dropped, side10 held), so 4/6 is the grip classes,
  not per-try fidelity.
- **The squeeze-out edge doesn't move**: 18 -> 20 mm with the solver off (patchy to 28 on a coarse
  grid, which is the bench's +-1-step noise), vs the robot's 25-33. The edge is still geometry.
- **Suspect 2 (pads)**: cad vs hull matters only on the fit contact: edge 14 -> 18 mm, robot bench
  5/8 -> 7/8, no replay change on its own. Needed for any setting that holds firm grasps (fit +
  hull + solver off drops the empty can everywhere).
- **Suspect 3 (mass)**: no effect with the no-slip pass on; small with it off. Not a lever.
- The base contact matters more than any of the three: on the as-built contact (pad mu 1.5) nothing
  short of the solver fully off moves anything, and that version drops the cube on the bench.

**Recommendation: keep the built default (noslip 10, impratio 10, elliptic).** Don't switch to
noslip 0 / impratio 1: it trades the false successes for a 1-2 mm/s creep that the robot's firm
grasps don't show, so it would turn the twin's false "held" on shallow cans into false "dropped" on
long carries. If a pessimistic grip screen is wanted for rehearsal only (verdict at the lift,
not a carry), `--base fit --noslip 0 --impratio 1` (`BENCH_FIT` + `noslip_iterations=0, impratio=1.0`)
is the best found: replay 4/6, false successes 2/6, false drops 0/6, robot bench 8/8. The real fix
is still the step-6 measurement (pad shape / depth bias), and slow-mo of a real squeeze-out would
say whether real cans leave fast (geometry) or creep (contact).

Caveats: 6 replayable can tries, 1 held, two grip classes; the bench holds items with a loose
"hand", gravity off except in the drift test; edge verdicts flip within +-1 depth step.
