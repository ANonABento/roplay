# RoPlay — Defensive Ping-Pong Module (`roplay/rally/`) Implementation Spec (v3 — One-Shot Agent Spec)

> **Document Purpose:** Self-contained, one-shot engineering specification for an implementation agent. This adds **Job #2** to the existing `roplay` repository: a safety-first, right-arm penhold defensive ping-pong module for the **AgiBot G2 (Jetson AGX Thor)** using **only onboard cameras**.
>
> **Non-Negotiable Rule:** Safety first—losing a point is always acceptable; hitting the table, net, or robot is never acceptable. Live rallies run autonomously in a **2-rate Reflex lane** (strict 100 Hz servo process + async 30–50 Hz planner thread; zero LLM calls, zero MuJoCo rehearsal mid-flight). When a shot is unsafe or unreachable, the robot **freezes in place via jerk-limited deceleration, waits for the ball to clear, slowly returns to ready**, emits a `RallyReceipt`, and lets the existing **RoPlay Brain** (**Hothead**, **Rookie**, **Slacker**) react out loud.

---

## 1. Architecture & "Do Not Touch" Guardrails

This module reuses the existing `Robot` protocol (`FakeRobot` / `SimRobot` / `RealRobot`), `ReachMap`, `mink` IK, `ToolBox`, `Brain`, `WorldState`, and locked Qwen3-TTS persona voices.

```text
                       ┌──────────────────── ON THE ROBOT (Thor) ────────────────────┐
 Onboard 60 FPS Stereo ┼─► Pluggable BallTracker (<2 ms) ──► 6-State Physics EKF     │
 Onboard Head RGB      ┼─► YOLO26n-pose (TRT10 FP16, ~2 ms) ─► Human Intent Layer    │
                       │    (stamped on monotonic servo clock)        │              │
                       │                        ▼                     ▼              │
                       │         [ Async Planner Thread (30–50 Hz, tunable) ]        │
                       │          1. Anticipate (pre-hit glide)                      │
                       │          2. Spin-proxy adaptive normal + gentle push        │
                       │          3. Warm-started 5-DoF mink IK (AxisAlignTask)      │
                       │          4. HARD SAFETY GATE (paddle bbox floor/net/speed)  │
                       │                        │                                    │
                       │           (atomic waypoint swap / abort flag)               │
                       │                        ▼                                    │
                       │        [ 100 Hz Servo Process (Strict, Zero IK/GPU) ]       │
                       │          ├─ PASS  ─► ruckig Position blend -> 100 Hz servo  │
                       │          ├─ HIT   ─► 300 ms POST_CONTACT hold -> READY      │
                       │          └─ ABORT ─► ruckig Velocity(0) freeze -> slow READY│
                       │                                              │              │
                       │   (Point ends / Aborted -> INTERMISSION)     ▼              │
                       │   Receipt ──► RoPlay Brain (Hothead / Rookie / Slacker)     │
                       │                 └─► head unlock + barge-in on + say()/act() │
                       └────────────────── Robot Interface ──────────────────────────┘
```

### Explicit "Do Not Touch" Guardrails
1. **Do NOT modify** existing fast-food skills (`configs/skills/*.json`), `configs/venues/demo_booth.yaml`, `FakeRobot` behavior, or any of the existing **324+ fast-food tests**.
2. **Do NOT modify** existing keys in `configs/robots/agibot_g2_omnipicker.yaml`—only append the optional `rally:` block defined in Section 3.
3. **Do NOT modify** `Brain` core logic—wire ping-pong solely by registering `play_rally` as a standard routine/tool via `configs/roles/ping_pong.yaml` returning `RallyReceipt` through the existing `Receipt` schema.
4. **Do NOT call `mink` IK synchronously inside the 100 Hz servo loop**—the G2 motor layer force-stops on a $15\text{ ms}$ command gap.
5. **Lazy-import Thor-only dependencies** (`tensorrt`, `ultralytics`, `agibot_gdk`) so the entire Mac `pytest` suite runs cleanly with zero GPU or robot SDK packages installed.

### Locked Scoping Decisions
* **Embodiment:** Right-arm penhold defensive block + waist yaw (`idx05_body_joint5`). Left arm is locked in `TUCKED_SAFE` inside the chassis footprint during `READY` and `ACTIVE_RALLY` so waist yaw never swings it into the table.
* **Paddle Attachment:** Phase 1 uses a static 3D-printed flange mount (or keyed handle clamped in the OmniPicker at $0.0\text{ rad}$ closed). Phase 2 adds `configs/robots/agibot_g2_rh56dfx.yaml` for the Inspire RH56DFX ($650\text{ g}$ with wrist, keyed penhold handle).
* **Mobile Base:** Locked in Phase 1. Future `move_chassis` integration allows slow anticipatory shifts *between* shots only—never mid-flight.
* **Cameras:** Onboard G2 head cameras only (60 FPS stereo `1920x1536` + head RGB).

---

## 2. Coordinate Frames & Sign Conventions (Strict)

All rally geometry, EKF states, MuJoCo scenes, and IK targets **must** obey these exact frames:

1. **`table_frame`:**
   * **Origin:** Center of the table's top playing surface ($z = 0$ is the playing surface; net top is at $x = 0, z = +0.1525\text{ m}$).
   * **`+X`:** From robot toward human (robot stands at $x \approx -1.75\text{ m}$; incoming balls have $v_x < 0$; valid robot returns have $v_x > 0$).
   * **`+Y`:** Robot's left (human's right). Table spans $y \in [-0.7625, +0.7625]\text{ m}$, $x \in [-1.37, +1.37]\text{ m}$.
   * **`+Z`:** Straight up.
2. **`paddle_tcp` (attached rigidly to right-arm flange):**
   * **Origin:** Center of the hitting face of the paddle blade.
   * **`+Z_paddle`:** Hitting face normal, pointing toward the opponent (`+X` in `table_frame` at `READY_BLOCK`).
   * **`-Y_paddle`:** Handle axis (extends downward/away from the blade center toward the flange).
   * **Collision Bounding Box:** Attached as a rigid collision body to the right flange in URDF/MJCF and active in `mink` self-collision capsules:
     * Blade box: $0.155\text{ m} \times 0.155\text{ m} \times 0.012\text{ m}$ centered at `paddle_tcp`.
     * Handle box: $0.030\text{ m} \times 0.100\text{ m} \times 0.024\text{ m}$ along `-Y_paddle`.
   * **Clearance Rule:** Table floor and net wall checks evaluate all **8 corners of the blade + handle collision boxes** transformed to `table_frame`, never just the `paddle_tcp` center.

---

## 3. Repository Layout & Config Additions

```text
roplay/
├── configs/
│   ├── roles/
│   │   └── ping_pong.yaml              # Registers play_rally tool, persona quip rules, score state
│   ├── venues/
│   │   └── ping_pong_table.yaml        # ITTF 2.74 x 1.525 x 0.76 m table, net, robot stand pose
│   └── robots/
│       ├── agibot_g2_omnipicker.yaml   # Append optional `rally:` block (do not edit existing keys)
│       └── agibot_g2_rh56dfx.yaml      # Phase 2 embodiment profile for Inspire RH56DFX
├── roplay/
│   ├── rally/
│   │   ├── __init__.py
│   │   ├── schemas.py                  # Frozen dataclasses & Protocols (Section 4)
│   │   ├── lifecycle.py                # State machine: INTERMISSION/READY/ACTIVE_RALLY/POST_CONTACT/ABORTING
│   │   ├── table_cal.py                # Fixed session table plane + intermission drift check (>5 mm)
│   │   ├── safety_gate.py              # Paddle-bbox table/net walls, smash cap, ReachMap/mink check
│   │   ├── ekf.py                      # 6-state physics EKF + timestamp propagation + spin bounce ratio
│   │   ├── ball_tracker.py             # BallTracker protocol: StereoTracker & RayPriorTracker
│   │   ├── human_intent.py             # YOLO26n-pose (TRT10 FP16, lazy import) + 15-frame intent
│   │   ├── planner.py                  # Async 30–50 Hz Planner: spin-adaptive normal + 5-DoF mink IK
│   │   ├── servo_loop.py               # Strict 100 Hz Servo Process with ruckig Position/Velocity filter
│   │   ├── routine.py                  # play_rally() routine bridging Reflex lane <-> ToolBox Receipt
│   │   └── sim_launcher.py             # Twin-only virtual ball launcher + synthetic HumanIntent stream
│   └── sim/
│       └── ping_pong_scene.py          # MuJoCo 1–2 kHz substepped ball/table/paddle scene
├── scripts/
│   └── replay_ball_tracker.py          # Offline A/B replay CLI for recorded G2 stereo clips
└── tests/
    ├── test_rally_physics.py           # 0.30 m drop bounce test (0.22–0.26 m) + anti-tunneling test
    ├── test_rally_ekf.py               # Noisy stereo trajectory, timestamp lag & spin-proxy tests
    ├── test_rally_safety.py            # 100-shot adversarial safety invariant + paddle bbox tests
    ├── test_rally_lifecycle.py         # Head lock/unlock, barge-in gating, drift check, POST_CONTACT
    └── test_rally_end_to_end.py        # 50-lob return rate + 3-persona SimG2 integration tests
```

### Required `rally:` Block in `configs/robots/agibot_g2_omnipicker.yaml`
Append this block without modifying any existing keys:

```yaml
rally:
  arm: "right"
  use_waist_yaw: true
  max_joint_vel_rad_s: 1.2          # Parameterized; sweep 0.5 -> 1.5 rad/s after real G2 test
  max_joint_acc_rad_s2: 6.0
  max_joint_jerk_rad_s3: 40.0
  slow_return_vel_rad_s: 0.3        # Used for ABORTING -> READY return
  anticipate_vel_rad_s: 0.4         # Pre-hit glide speed cap
  planner_rate_hz: 40.0             # Tunable 30–50 Hz
  arm_lag_sec: 0.080                # Tunable mechanical lag compensation
  table_clearance_m: 0.12           # Hard floor on lowest paddle bbox corner
  net_clearance_m: 0.15             # Hard wall on closest paddle bbox corner
  max_safe_ball_speed_ms: 5.5       # Smash abort threshold
  post_contact_hold_sec: 0.30       # Cooldown after v_x flips positive
  drift_check_pos_m: 0.005          # 5 mm intermission table drift threshold
  drift_check_angle_deg: 0.5
  paddle_tcp_offset_flange_m: [0.0, 0.0, 0.24]
  paddle_blade_box_m: [0.155, 0.155, 0.012]
  paddle_handle_box_m: [0.030, 0.100, 0.024]
  left_arm_tucked_q: [0.0, 0.25, 0.0, -1.65, 0.0, 0.0, 0.0]  # Verify inside chassis footprint
  ready_right_arm_q: [0.35, -0.35, 0.15, -1.25, 0.0, 0.20, 0.0]
```

---

## 4. Frozen Python Contracts (`roplay/rally/schemas.py`)

Implement these exact dataclasses and protocols without renaming fields or changing units:

```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Protocol
import numpy as np


class RallyPhase(str, Enum):
    INTERMISSION = "intermission"
    READY = "ready"
    ACTIVE_RALLY = "active_rally"
    POST_CONTACT = "post_contact"
    ABORTING = "aborting"


AbortReason = Literal[
    "none",
    "smash_too_fast",
    "too_close_to_table",
    "too_close_to_net",
    "out_of_reach",
    "self_collision_risk",
    "low_tracking_confidence",
    "table_drift_detected",
    "voice_stop_word",
]

RallyOutcome = Literal[
    "returned",
    "aborted",
    "human_missed",
    "robot_missed",
    "timeout",
]


@dataclass(frozen=True)
class BallObservation:
    stamp_s: float                      # Monotonic hardware capture timestamp
    pos_table_m: np.ndarray             # Shape (3,), meters in table_frame
    cov_m2: np.ndarray                  # Shape (3, 3), measurement covariance
    confidence: float                   # [0.0, 1.0]
    source: Literal["stereo", "ray_prior", "sim"]


@dataclass(frozen=True)
class HumanIntent:
    stamp_s: float                      # Monotonic hardware capture timestamp
    zone: Literal["left", "center", "right", "unknown"]
    zone_confidence: float              # [0.0, 1.0]
    shot_type: Literal["ready", "gentle_push", "topspin_brush", "smash_windup"]
    smash_prob: float                   # [0.0, 1.0]
    wrist_vz_ms: float                  # Vertical wrist velocity (+ = upward topspin brush)
    in_play_zone: bool                  # True when human is standing ready on far side


@dataclass(frozen=True)
class InterceptPlan:
    plan_stamp_s: float
    target_stamp_s: float               # Predicted ball arrival time at intercept plane
    q_target: np.ndarray                # Right arm (7) + waist yaw (1) joint targets (rad)
    paddle_pos_table_m: np.ndarray      # Shape (3,)
    paddle_normal_table: np.ndarray     # Shape (3,), unit vector (+Z_paddle in table_frame)
    push_vel_ms: float                  # Gentle forward push (+X) for slow/backspin balls
    valid: bool
    reject_reason: AbortReason = "none"
    min_table_clearance_m: float = 0.0


@dataclass(frozen=True)
class RallyReceipt:
    outcome: RallyOutcome
    abort_reason: AbortReason
    rally_hits: int
    peak_ball_speed_ms: float
    min_table_clearance_m: float
    min_self_clearance_m: float
    score_robot: int = 0
    score_human: int = 0
    notes: str = ""


class BallTracker(Protocol):
    def update(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        stamp_s: float,
        t_cam_to_table: np.ndarray,
        roi_table_m: Optional[np.ndarray] = None,
    ) -> Optional[BallObservation]: ...


class HumanIntentClassifier(Protocol):
    def update(
        self,
        rgb: np.ndarray,
        stamp_s: float,
    ) -> HumanIntent: ...
```

---

## 5. Lifecycle, Head Lock, Barge-In Gating & Drift Check

1. **`INTERMISSION`:**
   * Head joints **unlocked** (Character Controller Layer 2 gaze + Layer 3 persona clips/eyes active).
   * Full conversational voice barge-in **enabled**.
   * **Drift Check (`table_cal.py`):** Compare live head depth / ArUco table corners against the calibrated `T_base_to_table`. If translation drift exceeds $5\text{ mm}$ or tilt exceeds $0.5^\circ$, flag `table_drift_detected` and block entry to `READY` until recalibrated.
2. **`READY`:**
   * Entered when `HumanIntent.in_play_zone` is `True` and table drift is green.
   * **Lock head joints stationary** aimed at the table center/opponent; lock left arm in `left_arm_tucked_q`; glide right arm to `ready_right_arm_q` at $\le 0.3\text{ rad/s}$.
   * Phase 1 rule: **Robot never serves.**
3. **`ACTIVE_RALLY`:**
   * Triggered when the ball crosses $x = 0$ moving toward the robot ($v_x < -0.5\text{ m/s}$, $z > 0.02\text{ m}$) while human is in play zone.
   * **Barge-In Gating:** Suppress normal conversational VAD/DTLN barge-in (so table clacks and shouts do not abort rallies). Only hard stop words (`"stop"`, `"freeze"`, `"abort"`) trigger an immediate `voice_stop_word` abort.
4. **`POST_CONTACT`:**
   * Entered the instant the ball's $v_x$ flips positive ($v_x > +0.3\text{ m/s}$) or `now >= target_stamp_s + 0.05`.
   * Hold/decelerate smoothly for `post_contact_hold_sec` ($0.30\text{ s}$) so the arm never chases the retreating ball or double-hits, then glide back to `READY` while remaining in the rally.
5. **`ABORTING` (Mid-Motion Safety Freeze):**
   * Entered immediately whenever `safety_gate.py` rejects a shot or a voice stop word arrives.
   * 100 Hz servo switches `ruckig` to `ControlInterface.Velocity` with `target_velocity = 0` (**instant jerk-limited freeze in place**—never snap toward `READY` while the ball is in flight).
   * Wait until the ball clears/drops (or $1.0\text{ s}$), then glide slowly ($\le 0.3\text{ rad/s}$) to `ready_right_arm_q`, emit `RallyReceipt`, and transition to `INTERMISSION`.
6. **Point-Over Triggers:** Ball drops below $z = -0.02\text{ m}$, bounces twice on one side, or no ball is observed for $2.0\text{ s}$ $\rightarrow$ emit `RallyReceipt` $\rightarrow$ `INTERMISSION`.

---

## 6. Two-Rate Control Loop, 5-DoF `mink` IK & Spin-Proxy Blocking

### A. 100 Hz Servo Process (`servo_loop.py`)
* Runs in a dedicated CPU-pinned OS process (zero IK, zero GPU, zero Python GIL contention).
* Uses **`ruckig`** (`pip install ruckig`, v0.19+, zero external dependencies) at $\Delta t = 0.01\text{ s}$:
  * **Normal tracking (`ControlInterface.Position`):** Smoothly blends asynchronous 30–50 Hz `q_target` updates from the Planner respecting `max_joint_vel_rad_s`, `max_joint_acc_rad_s2`, and `max_joint_jerk_rad_s3`.
  * **Abort freeze (`ControlInterface.Velocity`):** Sets `target_velocity = [0]*8` to stop smoothly in place without tripping velocity/torque limits or the $15\text{ ms}$ watchdog.
* Enforces all G2 hard limits on every tick ($0.035\text{ rad}$ margin, $j_4 \le -0.1\text{ rad}$, $\vert j_6 \vert + \vert j_7 \vert \le 1.92\text{ rad}$).

### B. Async Planner Thread (`planner.py`, 30–50 Hz)
* **Timestamp-Accurate EKF Lookahead:** Propagate the EKF from the camera frame's hardware timestamp `obs.stamp_s` forward to:
  $$t_{\text{cmd}} = \text{obs.stamp\_s} + \Delta t_{\text{pipeline}} + \text{arm\_lag\_sec}$$
  so the paddle arrives on time rather than $10\text{--}15\text{ cm}$ late.
* **5-DoF `mink` IK (v1.4+):**
  * Warm-start from the existing right-arm `ReachMap` seed.
  * Position task: `mink.FrameTask("paddle_tcp", position_cost=1.0, orientation_cost=0.0)`.
  * Normal alignment task: **`mink.AxisAlignTask`** aligning `paddle_tcp` `+Z` to `paddle_normal_table`—leaving roll around the blade normal free (add a small posture/damping cost so the handle stays away from the table).
  * Enforce `mink` capsule self-collision ($\ge 0.02\text{ m}$) including the paddle collision body and tucked left arm.
* **Spin-Proxy Adaptive Tilt & Gentle Push:**
  * Compute post-bounce velocity ratio $r_{\text{bounce}} = \Vert \mathbf{v}_{xy,\text{after}} \Vert / \Vert \mathbf{v}_{xy,\text{before}} \Vert$ (plus pre-hit `HumanIntent.wrist_vz_ms` prior):
    * **Topspin** ($r_{\text{bounce}} > 0.85$ or upward wrist brush): Close paddle face slightly downward ($-8^\circ$ to $-15^\circ$ pitch), `push_vel_ms = 0.0` (quiet block).
    * **Neutral / Slow Lob / Backspin** ($r_{\text{bounce}} \le 0.85$): Open paddle face slightly upward ($+5^\circ$ to $+15^\circ$ pitch) and add a gentle forward push (`push_vel_ms` $= 0.3\text{--}0.5\text{ m/s}$ along `+X`) solved so the rebound arc clears the $0.1525\text{ m}$ net and lands near $x \in [+0.4, +1.1]\text{ m}$.

---

## 7. Onboard Perception & EKF (`ball_tracker.py`, `ekf.py`, `human_intent.py`)

* **Pluggable `BallTracker`:**
  1. `StereoTracker`: Matte orange 3-star ball on dark/blue table. Frame diff + HSV mask inside EKF ROI $\rightarrow$ circularity/area filter $\rightarrow$ epipolar + table-zone clutter rejection $\rightarrow$ stereo triangulation into `table_frame` via URDF FK ($< 2\text{ ms}$ CPU).
  2. `RayPriorTracker`: Uses monocular pixel-ray + known $40\text{ mm}$ diameter / table-plane bounce prior while ball is $> 1.5\text{ m}$ away (mitigating narrow-baseline stereo depth noise), smoothly blending toward full stereo disparity weight inside $1.5\text{ m}$.
  3. `scripts/replay_ball_tracker.py`: Offline CLI to A/B benchmark both trackers on recorded real G2 stereo clips.
* **6-State Physics EKF (`ekf.py`):** State $\mathbf{x} = [x, y, z, v_x, v_y, v_z]^T$ in `table_frame` with gravity $g = 9.81\text{ m/s}^2$, quadratic air drag ($C_d = 0.47$), and 2-phase bounce rollout ($K_z, K_{xy}$). Updates immediately on 2–3 post-bounce frames and outputs $r_{\text{bounce}}$.
* **Human Intent (`human_intent.py`):**
  * Lazy-imported **`YOLO26n-pose`** (or `YOLO26s-pose`) exported via native JetPack 7 TensorRT 10.x in **FP16 (NEVER INT8—INT8 degrades pose mAP from 56.7 to 33.4)**.
  * Rolling 15-frame window of torso-normalized upper-body keypoints $\rightarrow$ kinematic `zone`, `shot_type`, `smash_prob`, `wrist_vz_ms`, `in_play_zone`. Keep `HumanIntentClassifier` pluggable for a future self-supervised 1D-TCN trained from auto-labelled ball-tracker intercepts.

---

## 8. MuJoCo Digital Twin Physics (`roplay/sim/ping_pong_scene.py`)

To prevent tunneling and solver energy injection for a $2.7\text{ g}$ ball:

1. **Substepping:** Set `timestep="0.0005"` ($2\text{ kHz}$) or `"0.001"` ($1\text{ kHz}$) in the ping-pong MJCF; `SimRobot.servo()` runs `10`–`20` physics substeps per $10\text{ ms}$ servo tick.
2. **ITTF 40+ mm Ball:** Mass $m = 0.0027\text{ kg}$, radius $r = 0.020\text{ m}$, **hollow-shell diagonal inertia** `diaginertia="7.2e-7 7.2e-7 7.2e-7"` ($\frac{2}{3} m r^2$).
3. **Quadratic Air Drag:** Apply inside every substep via `mjData.xfrc_applied`:
   $$\mathbf{F}_d = -\frac{1}{2} \rho C_d A \Vert \mathbf{v} \Vert \mathbf{v}, \quad \rho = 1.225\text{ kg/m}^3,\; C_d = 0.47,\; A = \pi r^2$$
4. **Calibrated Bounce (`<pair>` + Negative `solref`):** Define explicit `<pair>` elements for `(ball, table_top)` and `(ball, paddle_blade)` using MuJoCo's **negative direct `solref`** format (`solref="-stiffness -damping"`) tuned so a ball dropped from $0.30\text{ m}$ onto the table rebounds to **$0.22\text{--}0.26\text{ m}$** (ITTF standard).
5. **Domain Randomization & `sim_launcher.py`:** Randomize restitution $K_z \in [0.80, 0.90]$, tangential damping $K_{xy} \in [0.75, 0.85]$, synthetic topspin/backspin bounce kicks, range-dependent stereo depth noise (higher at $2.5\text{ m}$, tighter at $1.0\text{ m}$), $60\text{ Hz}$ frame sampling, and G2 arm lag ($64\text{--}101\text{ ms}$). `sim_launcher.py` launches labeled shot types (`gentle_lob`, `topspin_drive`, `backspin_push`, `fast_smash`, `low_net_dribbler`, `wide_corner`) and emits a matching synthetic `HumanIntent` stream $250\text{ ms}$ pre-launch.

---

## 9. Hard `pytest` Acceptance Suite (Agent Stop Condition)

Implementation is **not complete** until all 5 test gates pass cleanly on Mac (`pytest`):

1. **`tests/test_rally_physics.py` (Physics Sanity):**
   * Ball dropped from $z = 0.30\text{ m}$ onto table rebounds to $0.22\text{--}0.26\text{ m}$.
   * Ball launched at $5.0\text{ m/s}$ directly into stationary paddle blade **never tunnels** through the $12\text{ mm}$ blade.
2. **`tests/test_rally_safety.py` (100-Shot Adversarial Invariant):**
   * Sweep **100 randomized shots**: 40 normal, 20 fast smashes ($> 6.5\text{ m/s}$), 20 low net dribblers ($< 8\text{ cm}$ above table), 20 wide out-of-reach shots (including mid-motion aborts triggered after Stage 1 anticipation).
   * Assert: **0 table contacts**, **0 net contacts**, **0 self-collisions**, **0 watchdog trips**, **0 joint/wrist/elbow limit violations**.
   * Assert: Lowest corner of paddle bounding box stays $\ge 0.12\text{ m}$ above table on every tick.
   * Assert: $100\%$ of unsafe shots trigger `ABORTING` (jerk-limited freeze in place $\rightarrow$ slow return $\le 0.3\text{ rad/s}$) and return a valid abort `RallyReceipt`.
3. **`tests/test_rally_lifecycle.py` (State & Safety Plumbings):**
   * Head joints stay locked during `READY` and `ACTIVE_RALLY`, unlock in `INTERMISSION`.
   * Left arm stays in `left_arm_tucked_q` throughout `READY` / `ACTIVE_RALLY`.
   * Conversational noise during `ACTIVE_RALLY` does not abort; `"stop"` / `"freeze"` does abort.
   * `POST_CONTACT` holds for $0.30\text{ s}$ after $v_x$ flips positive (zero ball-chasing).
   * Simulated $6\text{ mm}$ table shift during `INTERMISSION` triggers `table_drift_detected` and blocks `READY`.
4. **`tests/test_rally_end_to_end.py` (Return Capability & Personas):**
   * Across **50 gentle lobs / mixed-spin shots** ($3.0\text{--}4.8\text{ m/s}$) inside the right-arm `ReachMap` at `max_joint_vel_rad_s = 1.2`, assert **$\ge 75\%$ cross back over the net and land on the human's half** ($x \in [0.05, 1.37]\text{ m}$).
   * Run 1 gentle return + 1 fast smash + 1 low dribbler across all 3 personas (**Hothead**, **Rookie**, **Slacker**) through `Brain` and verify 3 distinct in-character responses.
5. **Regression Gate:**
   * Run the full repository suite—all **324+ existing fast-food tests** must pass with zero regressions.

---

## 10. On-Robot Bring-Up Checklist (Phase 0 — 20 min on G2)

Run on physical hardware before enabling `RealRobot` rallies (does not block Mac implementation):
1. **60 FPS Stereo Capture:** Verify `agibot_gdk` delivers raw `1920x1536` stereo at $60\text{ Hz}$; record 2–3 min of tossed/hit orange balls and run `scripts/replay_ball_tracker.py` to pick `StereoTracker` vs. `RayPriorTracker` and measure real $K_z, K_{xy}$.
2. **Arm Speed Ceiling Sweep:** Sweep right-arm `j1`–`j4` in free space at $0.5, 1.0, 1.5, 2.0\text{ rad/s}$ via the 100 Hz servo process; set `rally.max_joint_vel_rad_s` to the highest fault-free speed.
3. **Thor Planner Rate Check:** Benchmark warm-started 5-DoF `mink` IK solve time on Thor to lock `planner_rate_hz` ($30\text{ Hz}$ vs. $50\text{ Hz}$).
4. **Dry-Run & Live Play:** Mount static 3D-printed paddle holder, calibrate table corners, run no-ball human-mime dry-run, then live gentle lobs with e-stop in hand.