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
| rest angle -0.10 rad (tips closer) | 10-37 mm |
| rest angle +0.05 / +0.10 rad (splayed) | 19-34 / ~22-31 mm, patchy; +0.15 holds nothing |

- Neither lever moves the shallow edge to the robot's 25-33 mm without breaking the deep side. The CAD
  pads form a notch: the gap is narrowest ~15 mm behind the tips (57 mm vs 66 mm at the tip and
  60 mm at 30 mm, at a 60 mm command), and the twin's shallow edge sits just behind that notch.
- The twin also *loses deep cans*: at 37-40 mm it pushes the can 60-70 mm out of the fingers. The
  robot's deep side was never measured. The robot-day depth sweep now includes 37 and 40 mm.
- Bench caveat: "held" needs the last settle to land more than `CONTACT_LAG_M` wide of the command.
  At the margin this flips (31 mm: pinched, moved 5 mm, scored as out), so single-depth verdicts
  are +/-1 step noisy. Read the band, not one cell.

So the twin-only levers are exhausted: the pad shape (or a depth bias in how the robot's depth
was estimated) has to come from the robot-day bench (step 6), not from a fit.
