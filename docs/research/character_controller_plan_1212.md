# Character controller plan (12-12)

Inputs:
- `character_controller_research_1212.md`: how games and expressive robots do it.
- `vendor_vs_ours_motion_1212.md`: why AgiBot's wave looks better.
- The gesture-stack survey of 12-12 (summarised in §1).

Rule over everything: **speed first**. A gesture never delays speech or the next reply.

## 1. Where we are

- **A gesture is one fixed plan:** way in, clip, way out. It is rehearsed whole in the twin, then played.
  - The ways in and out run at the old `approach` class (0.4 rad/s, rest to rest). That is why a nod takes 8 s and a wave 11 s; the clips themselves are about 3 s and 1.3 s.
- **`act` is not a job** (`brain_link.NOT_A_JOB`). Any speech holds the arm mid-pose (barge.py:137, real_g2.py:650), and nothing returns it to rest.
  - Head-only gestures ignore the hold.
  - The next turn waits for the gesture.
- **Safety means a whole plan was rehearsed** (`check_rehearsal`, the tube, per-tick checks). A variable-length hold or a live blend has no safe route today.
- **Layering exists only in the twin** (`body_lane.Overlay`), because one process owns the robot's servo stream.
- **The vendor wave is one continuous recorded motion:** raise, a side-to-side wave pivoting at the elbow, lower. It takes 3.8 s with bell-shaped speed and no stops. The palm faces forward, the hand is high and in front, and the head and waist add small motion. Every vendor clip starts and ends in one shared stance.
- **Our wave** is a fore-aft wrist flap with the palm about 43° off. Its two stops and slow joint-line ways take 5.4 of its 7.9 s, and every other joint is frozen.

## 2. Architecture

**One controller in the process that owns the servo stream** (the gesture player's 100 Hz loop). It composes every tick from body-part channels, then sends the result through a limiter and the existing per-tick checks.

```
brain / voice events ──► controller ──► channels: torso | head | l_arm | r_arm
 (thinking, speaking,      (state per channel: idle → in → stroke ⟲ → hold ⟲ → out → idle)
  listening, stop word)              │  + additive head layer (nod over a held arm pose)
                                     ▼
                       limiter (vendor envelope: vel / acc per joint)
                                     ▼
                       existing checks (step, link point, tube, reflex, gate)
```

### 2.1 Clips with phases and one stance

- Each clip has `in`, `stroke` (loopable cycles), `hold` (a pose, optionally with small motion) and `out`, plus sync markers (`ready`, `stroke_peak`, `relax`). This is BML's sync points in the shape of Unreal's montage sections.
- Every clip starts and ends in a **shared social stance**, as the vendor clips do. Any clip can then follow any other with no way in or way out: a motion graph. The ways disappear, and so do 5 of the 8 s.
- **Library:** the vendor clips are the base (wave, nod, thinking, bow, handRaise, idle_*). Their phases are cut at speed minima.
  - They stay on the robot and in `~/roplay_data`, not in git; only numbers and source paths go in git.
  - Our video-to-gesture factory keeps working, but it must pass the criteria in §2.6.

### 2.2 Safety: rehearsed pieces, sequenced at run time

- **Pieces:** each phase is a piece, rehearsed once in the twin from the stance or the preceding join pose. That happens at clearance time, not on every play. At run time the controller only chains pieces whose join poses match (within `start_tol`).
- **Holds:** a hold is a cleared still pose, safe for any length. Small motion in a hold stays inside a small cleared box around the pose.
- **Slowing down is free:** playing a cleared piece slower, or decelerating to a stop along it, sweeps the same space. The tube stays valid, so the per-tick checks still apply.
- **Interruption exit:** a stop part-way through a stroke exits by **rewinding along the path already played** back to the last join pose, then playing `out`. Reversing a cleared path is also inside the swept space. No new plan is needed and nothing is untested.

### 2.3 Hold until an event

- Events come from the voice loop: `thinking` (LLM busy), `speaking` (TTS playing), `listening`, `turn_end`, and the next `act`.
- Each clip's config maps them to phases. For example, `thinking`:
  - `in` on LLM start;
  - `hold` while thinking or speaking;
  - `out` when speech ends or a new gesture arrives;
  - a hold of at most `max_hold_s`, with idle sway after `sway_after_s`.
- Data, not code.

### 2.4 Interruption policy

- **Stop word:** decelerate to a stop within the vendor acceleration, then hold. After `stop_hold_s` of quiet, rewind and go to the stance. The demo-1 session owns full RESET; ask them about the auto-return.
- **Other speech:** the gesture carries on and the words are answered after it, the way `job_interrupt` already works for tasks. Exception: a gesture still in `in` jumps to `out` if the brain's next `act` replaces it.
- **Head-only gestures obey stop too.**

### 2.5 Layers

- **Now:** a head layer (nod, shake) added over an arm or torso **hold**.
  - Arm vs head is pre-checked once per (head clip × hold pose) pair in the twin, and the result cached. The thinking hand sits near the chin, so that pair could collide.
- **Later:** arm-over-arm and stroke-over-stroke layering, with a run-time self-collision check. That's the "joints as obstacles" problem: parked.

### 2.6 What counts as good motion

These numbers come from the vendor clips and are enforced by the factory and the clip check:
- no stop inside a gesture (speed above x% of peak between sync points);
- bell-shaped hand speed in `in` and `out` (a jerk bound);
- a wave pivots at the elbow side to side, palm facing forward (cos ≥ 0.9), hand above the shoulder and in front;
- a nod's pitch range is about 0.23 rad (ours is 0.92);
- secondary motion: small head and waist movement in arm gestures.

## 3. Milestones

| # | What | Why first | Size |
|---|---|---|---|
| M0 | Ways in and out at the clip's speed class, not `approach`; `act` becomes a job (stop words stop, other speech doesn't); head-only gestures obey stop; fix the apology line; the next turn never waits for a gesture; a `rest` action (rehearsed way from the current pose to the console start pose) | Gestures 8–11 s → ~3–4 s; no more freezing mid-pose; the LLM can go home after a stop. Small, in today's code | hours |
| M1 | Phased clip format plus the shared stance; vendor wave, nod, thinking and bow cut into pieces; piece rehearsal and a run-time chainer; `thinking` holds until speech ends | The core of the controller | 1–2 days |
| M2 | Stop with rewind exit; a new gesture takes over at the next join pose | Interruption done properly | 1 day |
| M3 | Head layer over arm holds (pair pre-check) | Nod while thinking | 1 day |
| M4 | Idle layer (breathing sway, glance hand-off); our factory clips held to the §2.6 numbers | Life between gestures | 1–2 days |
| Later | Arm-over-arm layering with self-collision at run time; motion generated live from the speech audio (RoboGesture-class, ~0.25 s to first motion) | Complex; not needed for the demo | |

Twin first for each milestone, then one robot session at the end of each (batched).

**M0 done (12-12, branch `charctl-m0`; twin only, robot session pending).**
- Ways in/out are timed under the clip's own class (`GestureSkill.class_caps` → `timing.way_samples`: per-joint caps, time-optimal then jerk-ramped, bell-shaped). NEAR is unchanged.
- Twin, envelope (operator) class, demo crouch, way in / clip / way out (`scripts/analysis/charctl_m0_durations.py`, `results/charctl/m0_durations_{before,after}.json`):

  | | before | after |
  |---|---|---|
  | nod | 2.51 / 2.75 / 2.75 = 8.01 s | 0.78 / 2.75 / 0.85 = 4.38 s |
  | wave | 3.03 / 2.53 / 2.38 = 7.94 s | 1.14 / 2.53 / 1.00 = 4.67 s |
  | thinking | 0.76 / 5.70 / 6.51 = 12.97 s | 0.61 / 5.70 / 2.39 = 8.70 s |
  | bow | 1.21 / 6.10 / 1.24 = 8.55 s | 0.84 / 6.10 / 0.86 = 7.80 s |
  | shake_head | 0.96 / 1.22 / 1.00 = 3.18 s | 0.37 / 1.22 / 0.38 = 1.97 s |

  All pass `check_rehearsal` at envelope and near. The clips themselves are untouched; making them faster (`person_floor`, the 1.5 rad/s operator cap) is M1 work.
- `act` is now a barge-in job, and gestures play off the turn (`roplay/social/gesture_runner.py`).
  - A stop word, "no" or a correction holds the gesture. That includes head-only gestures (`gesture_player.reflex_hold`) and a gesture still being rehearsed.
  - Other speech is answered while the gesture plays.
  - The next turn never waits for a gesture. A second `act` is queued (`defer_max_s`).
- The apology is now "Sorry, I couldn't do that just now." It is never said for a gesture the person stopped.
- `act(rest)` rehearses a way from the current pose to the console start pose and plays it through the same checks. From a wave stopped half-way it takes 1.57 s (envelope) or 4.18 s (near) in the open scene. At the demo table it is refused (nothing moves): the crouch puts the wrist 11.5 mm from `can_0`, inside the 23 mm planners' gap. Only a walk that starts there is exempt.

**M1 done (12-12, branch `charctl-m1`; twin only, robot session pending).**
- **Clip format.** `GestureParams.phases` holds `{ready, stroke_peak, relax}` (in, stroke, hold at relax, out). With no phases written, a hand-picked cut in `configs/gestures/character.yaml` `cuts` applies. Failing that, a vendor clip is cut in its motion (`roplay/factory/gesture/clip_phases.py`) at speed minima reaching 80 % of its excursion. Factory clips stay one stroke and play as in M0.
- **Vendor cuts** (`registry_vendor_full`, knots at 20 Hz): wave 30/41 of 84, thinking 33/84 of 132, bow_v2 37/52 of 104. The nod is all stroke.
- **Library.** `character.yaml` `library` maps wave, nod, thinking and bow to vendor clips. A vendor clip replaces the factory one only when it is cleared itself (`real_ok`). There is no vendor head shake.
- **Pieces and chain** (`roplay/runtime/g2/chain.py`). The pieces are a way in from the live pose, the stroke, a hold and a way out to the rest pose. Each is rehearsed from its join pose and passes `check_rehearsal`. `chain` refuses any piece more than `start_tol` from where the chain is, on every arm, torso and head joint.
  - A hold is the cleared still row repeated up to `max_hold_s`, marked in `Plan.holds`. `check_plan` refuses a span that moves. `play(hold=)` may leave it early.
  - The tube is the same set of poses with repeats dropped. `rehearsed.py` and `motion_gate.py` are untouched.
- **Events** (`roplay/social/voice_events.py`). These are read-only flags from the voice loop's own state: thinking, speaking, listening and next_act. `thinking` holds while the robot thinks or speaks, for at most 20 s.
- **Speed.** `person_floor` is dropped for recorded clips. Each piece is retimed uniformly, and only as much as the class needs.
- **Twin, open scene, from the demo crouch** (way in / stroke / hold / out, s; `results/charctl/m1_durations.json`):

  | | envelope | M0 | near | M0 |
  |---|---|---|---|---|
  | nod | 0.39 / 4.80 / – / 0.39 = 5.58 | 4.38 | 18.61 | 21.11 |
  | wave | 1.88 / 1.05 / – / 1.76 = 4.69 | 4.67 | 17.38 | 19.26 |
  | thinking | 1.69 / 3.71 / 0–20 / 1.78 = 7.18 + hold | 8.70 | 28.74 + hold | 33.20 |
  | bow | 1.48 / 1.23 / – / 1.61 = 4.32 | 7.80 | 13.24 | 27.12 |
  | shake_head (factory) | 1.97 | 1.97 | 8.57 | 8.57 |

  The vendor wave (3.84 s) is out of reach under the operator caps (1.425 rad/s, 0.98 m/s). The wave's stroke is retimed ×1.89 by the wrist's acceleration at the eased cut.
- **Demo table.** The nod and shake_head pass. The wave and thinking are refused at the way out: the crouch's wrist is 11.5 mm from `can_0`, as with M0's `rest`. The bow is refused at the way in: its torso dip takes the right arm into the table.

**M2 done (12-12, branch `charctl-m2`; twin only, robot session pending).**
- **Stop = brake, then hold.** A stop word no longer freezes the arm on the tick (the old hold asked ~v/dt, e.g. 60 rad/s² from 0.8 rad/s). `gesture_player.play` reads the reflex hook before each row. It then follows the same rehearsed rows, slowing as fast as each joint's vendor acceleration allows (`roplay/runtime/g2/brake.py`), and holds. Every braking row lies between rehearsed rows, no faster than the plan, and still goes through `RealG2.servo`'s per-tick checks. Nothing returns by itself. The gate's STOP and a lost dead-man stay the instant e-stop path. Head-only gestures brake the same way.
- **Leaving a stop.** The next `act` (`rest` or a gesture) rewinds first, back along the played path (time-reversed, rest to rest, within the same bound) to the last join pose (`Plan.joins`, set by `chain`), through every check of a play. Then it plays as usual: rest's way home, or a gesture's way in.
  - A rewind is not used when its rows' rehearsal is older than `rehearsal_max_age_s`, the scene changed, the checks refuse it (e.g. the interlock is now off for rows rehearsed at vendor_limits), or the robot moved. The act is then rehearsed from where the robot is (M0's way).
- **Pre-emption.** A gesture asked while a phased one plays takes over at the next join pose (`character.yaml preempt_on: [next_act]`), not after the whole way out. The same gesture asked again is dropped (the body lane's repeat rule), so it never pre-empts.
- **Bound.** Each joint's vendor acceleration, or the rehearsed plan's own peak where that is higher. The twin's chained bow asks its waist 1.06× the vendor acceleration in its own timing: a pre-existing planner overshoot, flagged.
  - A rewind arriving at a join that is not quite at rest (the bow's waist) slows to the first pace in `brake.PACES` that arrives at rest.
- **Twin, mid-stroke stop** (brake / rewind to the stroke's join, vendor_limits): wave 0.03 / 0.36 s, bow 0.06 / 0.81 s, nod 0.00 / 0.67 s. On every row of wave, nod and bow, at vendor_limits and at envelope, a brake exists: the longest is 0.46 s (bow), the wave's 0.16 s. A rewind exists from every row outside a still hold.
- **Cost.** A brake is computed once per stop: 0.2 ms median, 3.6 ms worst on the desktop. A rewind is computed before it plays, in ≤ 10 ms. Nothing on the reply path.

**M3 done (12-12, branch `charctl-m3`; twin only, robot session pending).**
- **Pair pre-check.** `character.yaml layers` lists the head gestures that may play over a held gesture (`thinking: [nod, shake_head]`). Each (head clip × hold pose) pair is rehearsed once in the twin at the pre-rehearsal (`RealGestures.precheck_layers`), never on a play's path. The head moves; the arms and torso hold. The twin's ClearanceGate judges it (8 mm robot to itself: the hand at the chin). Verdicts are cached per pose, scene and class, refusals too.
  - The layer is the clip's head motion as a change from its first knot (`head_layer.layer_deltas`). A clip that doesn't come back gets a minimum-jerk return no faster than its own peak. The vendor nod's one dip ends 48 mrad off.
  - The layer is made smaller, as the gesture skill does, when the full clip would leave a head joint's safe range (`fit_share`). It is never smaller than the clip's `min_scale`.
- **One stream.** A passing layer's rehearsed rows go into the held plan right after the hold span, each closed by one row of the hold pose (`Plan.layers`, `head_layer.with_layers`). `check_plan` therefore checks every layer row and every step in and out (`layer_problems` checks the layout). The tube is set from all the rows, and each row still goes through `RealG2.servo` and the head stream's step check. `ticks` jumps into a layer only when it is asked during the hold, then returns to the hold as far on as the layer took. A stop brakes along the layer's own rows, and the rewind goes to the layer's first row. No forbidden file was touched.
- **Run time.** The gesture runner offers a head gesture to the play under way (`layer`). If taken, it is `layered`: nothing is queued, so the hold isn't released for it. A pair that is unchecked, refused, or asked after the hold has ended is queued and plays after the hold, as before.
- **Twin, open scene, thinking** (`results/charctl/m3_layers.json`): nod passes at 70 % (the hold pitches the head to 0.33 rad; the full 0.21 rad dip would exceed the 0.47 limit), 1.50 s at vendor_limits/envelope, 6.13 s near. shake_head passes at full size, 3.61 / 17.67 s. Zero contacts, zero clearance violations, min gap 38 mm. Demo table: thinking itself is refused (the M1 way-out issue), so no layer. Pre-check 2.4–4.4 s, in the background; play path +0.7 ms (near +2.3 ms), off the turn.

**M4 done (12-12, branch `charctl-m4`; twin only, robot session pending).**
- **Idle layer** (`roplay/runtime/g2/idle.py`, `roplay/social/idle_layer.py`, `character.yaml idle`). A breath around the rest pose: head pitch −0.057 rad and waist pitch (`idx03_body_joint3`) −0.0104 rad, swelled and back every 5.72 s.
  - **Vendor numbers** (`results/charctl/m4_idle_numbers.json`). `vendor_idle_v1` is the only idle clip and moves the head only: yaw ±0.47 rad (a look-around, left to the glance), pitch RMS 0.057, period 11.44 s with a 5.72 s second harmonic. The waist is the vendor wave's 0.0104 rad swing.
  - **Safety.** The box (home ± each amplitude) is cleared in the twin by a tour of its corners. The breath is rehearsed too and must stay inside the box. It plays 4.6× slower than rehearsed; slowing down is free (§2.2). Every row still goes through `check_plan` and the per-tick checks.
- **Hand-off.** `gesture_player.play(leave=)` brakes the breath, then the breath goes home along the rehearsed rows (the M2 rewind) in ≤ 0.76 s (near: 1.03 s). Every gesture (`RealGestures.play`, wrapped) waits for that, so it starts from the pose its pre-rehearsal used (`PreRehearse.pose`).
  - The idle also yields to a head holder, a gesture's stop, and the glance: `SightLane.wants_head` is true once the conversation is quiet for `quiet_after_s`, which follows the 12-10 decision "idle, the glance owns the head".
  - A person's stop brakes and holds the breath (`RealGestures.stopped`). After 4 s of quiet it goes home and breathes again.
- **Switch.** `session.yaml idle_layer` is on for the social session only (`$ROPLAY_IDLE`). `character.yaml idle.enabled: false` covers every other session. Real player only.
- **Twin** (`results/charctl/m4_idle_twin.json`). The box and breath pass in the open and factory-table scenes at vendor_limits, envelope and near (≈1 s of rehearsal, in the background). `leave()` costs 0.13 µs per tick; the reply path costs nothing. At the demo table the box is refused: the crouch's gripper camera is 20.4 mm from `can_0`, inside the 23 mm gap (the M0/M1 issue).
- **§2.6 in the factory** (`roplay/factory/gesture/good_motion.py`; the gate scores every reference replay, `style: score`, or `enforce` to bar it). It checks no stop (<3 % of peak), bell-shaped ways (<20 % above 90 % of peak), LDLJ ≥ −12.5, and a palm-forward wave (≥ 0.9, hand 0.2 m up and 0.3 m forward).
  - The vendor waveOneHand passes and scores as the vendor comparison measured it: LDLJ −11.37, palm 0.951, 0 stops.
  - Every factory clip fails (`results/charctl/m4_good_motion.json`). The envelope wave has palm 0.66 and plateaued ways (0.54 / 0.47). The nod has 2 stops and plateaus of 0.40 / 0.44.

## 4. Decisions (user, 12-12)

1. **Rest pose = the start pose set in the console.** It is not the vendor's stance. Clips join through the rest pose, or through each other's join poses. A vendor clip's own raise and lower get replaced by a dynamic transition from wherever the arm is to the clip's first stroke pose.
2. **Full vendor speed everywhere, scaled dynamically.** The envelope applies to every phase, transitions included. Context scales it down: the vendor's own rule is 0.5x within 0.3 m of an obstacle or person (`vendor_envelope_1212.md`).
3. **Vendor clips are the base library** (on the robot and in `~/roplay_data`, out of git). They may be dropped once the factory's own clips pass the §2.6 numbers.
4. **Stop means a full stop and a hold.** A **`rest` action** is offered to the LLM: a dynamic transition from wherever the robot is to the console's start pose. Any next action likewise blends from the stopped pose to its start, so there's no separate RESET step. Pick-and-place home stays the demo-1 session's (`home.py`).
