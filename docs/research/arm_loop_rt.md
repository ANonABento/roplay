# Arm loop priority and the contact watch (12-06)

Two robot-runtime changes for demo 1, both approved on 12-06 (corner review, findings 1 and 2). Neither
changes what the arm is commanded to do, and no existing safety check was touched: the motion gate, the
dead-man, the tube, the speed caps, the stop paths and the watchdog are all as they were.

1. **The 100 Hz servo stream gets its own priority and is shielded from GC pauses** (`roplay/runtime/g2/servo_rt.py`).
2. **A logging-only contact watch** compares what the arm does with what it was told, every tick
   (`roplay/runtime/g2/contact_watch.py`). It never stops or alters motion.

## 1. The servo stream's priority

### The problem

In the voice-driven demo the arm's servo stream runs inside the voice process (`roplay/voice/table_live.py`,
`_real_robot`). `live.sh` started that process at `nice 5` so that voice would yield to motion, which means
the stream inherited the low priority meant for voice. It also shares one interpreter (the GIL) with STT,
VAD, TTS, the brain, the prelook and the drop-check capture. Nothing protected it from a full GC pass. The
robot's motor layer force-stops the arms after a 15 ms gap between commands (`control.watchdog_gap_s`).

### What changed

| piece | where | what it does |
|---|---|---|
| segment guard | `servo_rt.SegmentGuard`, entered by `RealG2` when a `g2common.Servo` stream starts, left at `end_servo` | GC disabled and the heap frozen (`gc.disable` + `gc.freeze`), GIL switch interval 5 ms -> 1 ms (`sys.setswitchinterval`). Both are restored exactly on exit (the GC stays off if it was off). Policy `fifo` (opt-in) also puts the streaming thread on `SCHED_FIFO` for the segment, if the user may. |
| motion thread | `servo_rt.boot()`, first thing in `voice/run.py`'s `main`; `TableLive._on_motion` | One long-lived thread that runs every real-arm tool and the way home at `close()`. It is started before anything is lowered, so it keeps the nice the process started with. Every other thread is then set to the voice nice. On Linux a thread may raise its own nice but never lower it, so the order matters. After each tool, `rt_idle()` turns the GC back on, even if a stream was left open, and any helper thread the tool started is lowered again. |
| live.sh | `roplay/runtime/g2/voice/live.sh` | Starts the process at `ROPLAY_MOTION_NICE` (0) and passes `ROPLAY_VOICE_NICE=5`, so voice is still at 5 and only the motion thread is at 0. `ROPLAY_SERVO_RT=off` gives back the behaviour from before 12-06: the whole process at 5, no guard, no motion thread. |
| per-move numbers | `g2common.Servo.sent_t`; `RealG2._segment_end`; `servo_rt.gap_summary` | One line per move (`[servo] move right N ticks: gap p50 / p99 / max, over 11 ms, over 15 ms (watchdog)`), in the session log (the voice process now logs RealG2's lines through `roplay.voice`). The receipt (`receipt()` and `receipt_now()`) gains `moves` (per move), `servo_gaps` (the run's worst) and `servo_rt` (how the process booted). These are logging only and never part of `ok`. |

Voice's own priority is not raised: its threads are at nice 5, exactly as before. Only the thread that
runs the arm's tools is at 0. That thread also runs the rehearsals, as it does today in `pick_place --real`,
which runs at nice 0.

SCHED_FIFO is **opt-in** (`ROPLAY_SERVO_RT=fifo`, priority `ROPLAY_SERVO_RT_PRIO`, default 10), for two
reasons. Our Thor user is `agi` and not root: `/data/roplay` is set up with `sudo`, and `docs/plan.md`
already notes "SCHED_FIFO / isolcpus: needs root". We don't know whether `RLIMIT_RTPRIO` allows it.
Second, a Python thread at RT priority that does CPU work between ticks, such as planning while a stream
object is still open, can starve `gdk_service` on the shared cores 11-13. `servo_rt.fifo_allowed()` checks
the limit, and `boot()` records the result (`fifo_allowed` in the `[voice] servo` log line).

### Before and after under load (Mac, `scripts/servo_load_bench.py`)

**The setup.** RealG2 streams 3 real-time moves (187 ticks each, real sleeps) to a stand-in arm (no
robot). The same process runs the voice-like load beside it:
- a 2 M-object long-lived heap, standing in for the models' Python objects;
- GC churn: cyclic objects that live for a few rounds;
- a numpy "feature" thread;
- N pure-Python "STT glue" threads at a given duty.

"off" is `ROPLAY_SERVO_RT=off`, the behaviour before this change; "auto" is the new default. Each mode runs
in its own process, one at a time. The Mac was shared with other agents during the runs. The raw results
are in `results/arm_loop_rt/`.

**Command gap** is the time between two servo commands: what the 15 ms watchdog sees. Each row covers all
561 ticks.

| load | mode | gap p50 (worst move) | gap p99 (worst move) | gap max | gaps over 15 ms |
|---|---|---|---|---|---|
| none | off | 10.0 | 14.6 | 14.8 | 0 |
| none | auto | 10.0 | 14.8 | 14.9 | 0 |
| voice-like: 1 Python thread at 30 % + numpy + churn | off | 10.9 | **553** | **585** | 45 |
| voice-like | auto | 10.4 | 18.0 | 18.6 | 32 |
| heavy: 2 Python threads at 100 % + numpy + churn | off | 68 | **882** | **1297** | 500 |
| heavy | auto (GIL switch 1 ms) | 17 | 56 | 61 | 351 |
| heavy | auto, `ROPLAY_SERVO_SWITCH_S=0.0002` | 10.0 | 17.8 | 20.4 | 24 |

**How to read it.**
- **The GC is the big one.** With the long-lived heap present, a full collection during a move held the
  GIL for 0.5-1.3 s: dozens of watchdog stops per move. The guard removes them all.
- **The Mac's floor is about 15 ms.** Even with no load, macOS oversleeps `time.sleep` by up to ~5 ms (timer
  coalescing), so p99 is about 14.7 ms in both modes. Most of the remaining over-15 ms gaps in the auto rows
  are this floor, not the stream. Linux on the Thor sleeps to within ~0.1 ms, so these Mac numbers cannot
  show the Thor's floor.
- **Under a saturating pure-Python load the GIL is next.** At a 1 ms switch interval the stream still waits
  ~5 ms per tick. At 0.2 ms it is back at the floor. The default stays at 1 ms: the voice stack measured
  ~5 % of a core while talking (`docs/voice_models.md`), far below this "heavy" case, and a shorter interval
  costs voice some throughput during moves. `ROPLAY_SERVO_SWITCH_S` sets it without a code change.
- **Priority can't be shown on the Mac.** macOS has no per-thread nice. On the Thor, `boot()` keeps the
  motion thread at nice 0 and voice at 5. Measure it there: the bench touches no robot, and
  `--voice-nice 5` reproduces live.sh's split.

### The proper split (b): a motion process. Designed, not built

**Not built, because it doesn't fit cleanly yet.**
- The demo's real pick isn't one precomputed trajectory. `RehearsedSkills` runs `SimSkills` live on
  `RealG2`: replayed segments (reach, carry, retreat) are mixed with closed-loop steps that read the arm
  between ticks (the step-close grip, the lift probe, the landed-short check, the reflex, the PAUSE rejoin).
- The GDK can only be initialised once per process. A motion process would own it, and the voice process's
  mirror, gripper and health reads would all become IPC.

That is the M-sized refactor the review estimated. Doing it the week of robot day would change the code
path the robot has been tested on.

**The design, for after robot day.**
- **Motion process** (`roplay/runtime/g2/motion_proc.py`).
  - Owns the GDK, the `Servo`, the motion gate checks, the dead-man, the one-mover lock, the speed rule,
    the tube and the contact watch, all exactly as in `RealG2` today. It runs at nice 0 (or FIFO), pinned
    to one of cores 11-13.
  - It takes **segments**: `{names, q[N][J] at 100 Hz, tube (rehearsed path + radius), stop_on: [...]}`.
    It streams each one on its own clock, independently of the voice process.
  - It answers **reads** (joints, end state, health) from a shared-memory snapshot that it refreshes at
    100 Hz.
- **Voice process.** `RealG2` becomes a thin client with the same `Robot` interface. `servo(names, q)`
  calls are batched into a segment by the skill (`stream(names, Q)`), and the skill's closed-loop steps
  become segments with an `until` condition that the motion process evaluates per tick (gripper stalled,
  contact, Z reached).
- **Stop channel.** The motion gate files are unchanged; the motion process reads them every tick, as
  `Servo.send` does today. The reflex (barge-in hold) becomes a message on the control socket and is also
  checked per tick, so a hold doesn't depend on the voice process being scheduled.
- **If the voice process dies or stalls**, the motion process finishes or holds the segment it has (the
  gate decides) and refuses new ones. The HAL's watchdog no longer depends on the voice process at all.
- **Migration.** Keep the in-process path as the default behind `ROPLAY_MOTION_PROC=1` until a robot day
  proves the split on the RealG2-over-fake-GDK harness (twin) first, then on the robot. Every safety check
  moves as a whole, unchanged. The tests in `tests/test_real_g2.py` run against both paths.

## 2. The contact watch (logging only)

`ContactWatch` runs in `RealG2._slack`: right after each command went out, before the wait for the next
tick. It reads only when there are at least 2 ms of slack (`get_joint_states` costs 0.00-0.03 ms on the
Thor, `docs/console_plan.md`). It never raises, never sleeps and never changes a command. Per tick:

- **Tracking residual.** Measured joint minus a first-order lag model of the commands sent. Tau is the
  profile's `speed_caps.tracking_lag_s` (0.075 s, the 12-02 stop test). The model is reset to the
  measured joints whenever the gate holds.
- **Torque residual**, when the GDK reports `effort` (it does: N*m, gravity included, `docs/g2_robot.md`).
  Measured effort minus the twin's torque for this tick: the mirror model's inverse dynamics (`mj_rne`:
  gravity + Coriolis at the measured joints and velocity) plus its Coulomb friction (`frictionloss`).
- **"Would have stopped"**: either residual over its proposed threshold for 3 measured ticks in a row.
  The proposed thresholds are tracking 30 mrad and torque 8 N*m (`ROPLAY_CONTACT_TRACK_RAD`,
  `ROPLAY_CONTACT_TORQUE_NM`, `ROPLAY_CONTACT_N_TICKS`). The first such tick of a move is logged
  (`[contact] would have stopped (torque, logging only) ...`). Each move's maxima (value, joint, time) and
  its would-stop count go into the receipt (`contact`) and the move's `[servo]` line.

`ROPLAY_CONTACT_WATCH=0` turns it off. The twin harness's fake GDK now reports `velocity` and `effort`
(`twin_hw.joint_states`). The twin compensates gravity in its bodies, so its gravity torque is added back
to the actuator force, as the real motor reports it.

### Numbers on the twin

RealG2 over the fake GDK, with SimRobot as the hardware (`tests/test_arm_loop_rt.py`; the scratch scripts
are summarised here).

| run | track max (mrad) | torque residual max (N*m) | would-stop ticks |
|---|---|---|---|
| free move, right shoulder +0.5 / elbow +0.4 rad at the 0.3 cap (343 ticks) | 17.0 | 0.6 | 0 |
| 12-05 voice run's pick + drop on twin hardware (4 moves, 3487 ticks, a cube in hand) | 16.5 | 1.3 | 0 |
| the same free move, a 4 cm block where the fingertips are 70 % along (twin physics only) | 69.5 | 27.8 | 131 (first at 2.13 s, by torque; tracking 12.6 mrad at that moment) |
| block sweep: 4 / 8 cm at 50 / 70 / 90 / 100 % along | 47-170 | 19-68 | 109-220, always torque first |
| stand-in lag arm (tau = the model's), free move | about 2 | (no effort) | 0 |

**Checked in the obstruction test:**
- the commands are the same tick for tick with and without the block, and with the watch on or off;
- nothing was refused, the twin raised no fault, and the receipt's `ok` is the same as the free run's.

**Other findings.**
- **Torque sees a contact first.** At the moment of the first would-stop tick the tracking residual was
  still under its limit: the joint impedance pushes before it lags.
- **Cost:** 0.18-0.26 ms worst per tick on the Mac (one `get_joint_states` + `mj_rne`), inside the slack.
- **The twin's free tracking is not the lag model.** Its free-motion tracking residual peaks at ~17 mrad,
  so the twin's arm isn't quite a 75 ms first-order lag. The real arm's will differ too: that number sets
  the real tracking threshold.

**Run on a loaded Mac:** `test_a1::test_realg2_on_the_twin_plans_and_lands_like_the_rehearsal[live4-can_0-right]`
failed once on `ok` (wall-clock late ticks in the twin) while the bench ran beside it. It passed on its own.
The watch's ~0.2 ms is part of each tick's wall time there.

## Robot day: what to check

1. **Boot line.** `[voice] servo policy=auto ... motion_nice=0 voice_nice_now=5 demoted=N fifo_allowed=...`
   in the session log. Also `ps -L -o tid,ni,comm -p $(cat $ROPLAY_DATA/live.pid)`: only the `motion`
   thread at 0, every other thread at 5. If `voice_nice_now` isn't 5, set `ROPLAY_SERVO_RT=off`: that
   restores the whole process at 5.
2. **Limits.** `ulimit -r` (RLIMIT_RTPRIO) for `agi`, and `chrt -p $(pgrep -f gdk_service)` plus `ps -L` on
   gdk_service, to see its policy and priority. FIFO stays off unless both look safe.
3. **Bench on the Thor before any motion.** It touches no robot and can't, because it loads a stand-in GDK:
   `python scripts/servo_load_bench.py --voice-nice 5 --cpu-threads 1 --duty 0.3` and the default heavy
   case. Compare off and auto on Linux. Try `ROPLAY_SERVO_SWITCH_S=0.0002` if auto still shows gaps over
   15 ms.
4. **Every real move's `[servo]` line.** Gap p99 and max, and gaps over 15 ms should be 0. The receipt's
   `servo_gaps` covers the run. Compare with the HAL's own `loop_interval_warn_count`.
5. **Contact numbers on free moves.** Look at `track_max_mrad` / `torque_max_nm` per move with no contact,
   including with an item in hand: the noise floor. Then do one deliberate push: an operator's hand
   against the forearm at the 0.3 cap, the E-stop in reach. Check:
   - **effort sign and units** against `mj_rne`: at rest the residual should be under ~1 N*m;
   - whether a one-tick shift of the lag model fits better (a GDK read may trail the command by a tick);
   - whether the 12-02 tau fits every joint.
6. **Then decide.** Thresholds above the free-move floor and below the push. Only after that, whether a
   would-stop becomes a motion-gate PAUSE. That is a separate change, and it needs
   its own approval.

## Files

- `roplay/runtime/g2/servo_rt.py`: segment guard, motion thread, boot, gap summary.
- `roplay/runtime/g2/contact_watch.py`: the contact watch.
- `roplay/runtime/g2/real_g2.py`: guard per segment, `rt_idle`, per-move lines, receipt `moves` /
  `servo_gaps` / `servo_rt` / `contact`.
- `roplay/runtime/g2/g2common.py`: `Servo.sent_t` (send timestamps).
- `roplay/voice/table_live.py`: tools and the way home on the motion thread; RealG2 lines into the session log.
- `roplay/runtime/g2/voice/run.py`, `live.sh`: `boot()` first; the process at nice 0, voice threads at 5.
- `roplay/runtime/navigation/twin_hw.py`, `tests/test_a1.py`: the fake GDK reports velocity and effort.
- `scripts/servo_load_bench.py`: the load bench. `results/arm_loop_rt/*.json` holds its runs.
- `tests/test_arm_loop_rt.py`: guard, gap summary, motion thread, per-move receipt, "the watch never
  changes a command", and the twin obstruction.
