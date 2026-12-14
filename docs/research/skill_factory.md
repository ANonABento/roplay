# Skill factory (Track E)

This file holds the design section for Phase 2 step 1 (skill interface, manifest, registry), written
by the skill-interface agent on 2026-12-07. The Phase 1 survey and the other build steps are added by
their own agents.

## Skill interface, manifest and registry (as built)

Code: `roplay/skills/manifest.py`, `roplay/skills/registry.py`. Test: `tests/test_skill_registry.py`.
Nothing else was edited. Nothing is wired into the brain yet (see Requests below).

### What a skill is

Something the decider calls by name. It gets the perceived object(s), the arguments and a robot. It
commands only through `robot.servo` and `robot.command_end_effector`, lets `Interrupted` go up, and
returns a `Receipt` (`roplay.storage.schemas.Receipt`, unchanged).

```python
# roplay/skills/manifest.py
@dataclass
class SkillContext:
    robot: Robot                      # guarded: reads + servo / end_servo / command_end_effector / wait
    manifest: SkillManifest
    objects: Dict[str, PerceivedObject]   # item argument name -> object
    args: Dict[str, str]
    doing: Callable[[str], None]      # stage name -> activity "name:stage:item"
    def receipt(self, status, say, stage=None, **data) -> Receipt: ...

class Skill(Protocol):                # kind: scripted (planner, scripted motion, server wrapper)
    def run(self, ctx: SkillContext) -> Receipt: ...

class Policy(Protocol):               # kind: policy (closed loop)
    def reset(self, ctx: SkillContext) -> None: ...
    def act(self, obs: Observation) -> ActionChunk: ...

# roplay/skills/registry.py
reg = SkillRegistry.load(folder)      # YAML only; no skill code or weights imported
reg.names(); reg.manifest(name); reg.tool_specs(embodiment_id); reg.schemas(choices, embodiment_id)
reg.check(name, robot, objects, args, real=False, rehearsal=None, holding=None) -> Optional[str]
reg.run(name, robot, objects, args, real=False, rehearsal=None, holding=None, watches=(), doing=None) -> Receipt
```

`Observation`: time since start, measured and commanded joints, end-effector states, the camera frames
named in `needs.cameras`, objects, args. `ActionChunk`: absolute joint targets at the policy's rate
(`q[steps, joints]`), optional end-effector commands per step, and `done / ok / say / data` for the last
chunk.

The policy runner (`run_policy`) asks for a chunk, streams `execute` of its `horizon` targets, then asks
again. Each action step is spread in a straight line over the servo ticks between two actions (10 Hz
policy on the 100 Hz servo = 10 ticks), so the stream stays at the servo rate. The policy rate must
divide the servo rate, or the run is refused.

A skill's code is imported the first time it runs (`roplay.models.registry.Lazy` and `resolve_target`,
the model slots' pattern). `entry` is `module:attr`: an instance, or a class / factory called with the
manifest (so a policy finds `weights`). The test checks the stub module is not in `sys.modules` after
loading the folder.

### The manifest

One YAML per skill, file name = skill name. Unknown fields are rejected. Default folder:
`configs/skill_manifests/` (does not exist yet; a missing folder is an empty registry;
`configs/skills/` is taken by the SkillPackage JSON files).

| Field | Meaning |
|---|---|
| `name`, `summary`, `args[] {name, kind, desc}` | What the decider sees. `kind` is one of the toolbox's kinds: `item`, `place`, `where`, `text`. A name equal to a built-in tool (`pick`, `fetch`, ...) is rejected. |
| `kind`, `entry`, `weights`, `version` | `scripted` or `policy`; where the code and checkpoint live. |
| `action` | Optional: the action-library entry it implements (`configs/library/actions/<action>.yaml`). |
| `needs {cameras, items, hand}` | Cameras (profile keys) and hand state are checked before the run. `items` (object-library categories) is recorded only; nothing checks it yet. |
| `safety {mode, guards}` | Reuses `roplay.library.Safety`: `rehearse` or `monitor`, guard names from `_guards.yaml` (checked against the mode). The brief's word `rehearsed` is accepted and stored as `rehearse`. A `policy` must be `monitor`. |
| `commands {joints, end_effectors, timeout_s, max_joint_vel_rad_s}` | What it may command. `arm:right` expands to that arm's joints. The speed may be lower than the profile's cap, never higher. |
| `policy {rate_hz, horizon, execute}` | Only for `kind: policy`. |
| `verified_embodiments {<embodiment_id>: {twin_eval, real, real_ok, note}}` | Rates reuse `roplay.library.Rate`. `real_ok` is set by a person. At least one entry. |
| `provenance {job, made, teacher, dataset, commit, note}` | The factory job that made it, or `handwritten`. |

`SkillPackage.verified_embodiments` (`EmbodimentVerification`) was not reused: it requires a
pre-grasp pose, which a general skill does not have.

### What `run` does

Before anything moves or loads, `check` refuses (status `refused`) for: unknown skill, missing
argument or object, an embodiment the skill is not verified on, a missing camera, the wrong hand state,
joints or end effectors the robot lacks, a manifest speed over the robot's cap, a policy rate that does
not divide the servo rate, an unhealthy robot, and on the real robot (`real=True`): a `rehearse` skill
without a passed rehearsal record, or a `monitor` skill without `real_ok`.

Then the skill gets a `GuardedRobot`. Outcomes:

| What happened | Receipt |
|---|---|
| Skill returned | Its receipt, plus `data.skill` (name, version, kind, safety mode, job) and `data.monitor` (ticks, top speed, cap, refusal). |
| `Interrupted` from the robot | `stopped`, stage = the stage it was in, `data.held_at`, `stopped_during`. Same shape as `SimSkills._stopped`. |
| The guard refused a command | `failed`, stage `monitor`. The refused tick is never sent. |
| Code or weights did not load | `failed`, stage `load`, nothing moved. |
| Any other exception | `failed`, stage `error`. |
| `SafetyViolation`, `MotionStopped`, `MotionOwned`, `HalRefused`, `OutOfRange` | Raised, not caught (matched by class name, as `RealG2.NO_RECOVER` does). |

### Results (2026-12-07, this Mac)

`PYTHONPATH=$PWD .venv/bin/python -m pytest tests/test_skill_registry.py -q` : 27 passed in 8.85 s.
The two twin tests (a scripted stub and an interrupted stub policy on `SimRobot`) take about 8 s of
that; they skip when `third_party/genie_sim_robot_model` is absent.

Covered: loading without importing; tool schemas inside a test `ToolBox` subclass equal to
`reg.schemas(tb.choices)`; a scripted run through the toolbox on `FakeRobot`; a reflex hold returning
`stopped`; refusals; a crash and a failed import as receipts; the guard's refusals with no command
reaching the robot; the time limit; a closed-loop stub policy (3 observations, 100 servo ticks); a
policy over the cap refused with zero ticks sent; 8 bad-manifest cases with the file and field named.

### Not built, not verified

- **Policy inference time.** `policy.act` is called between servo ticks and is not timed. In the twin
  and the fake robot the clock is virtual, so this costs nothing. On the robot a call longer than one
  tick (10 ms; the motor layer's watchdog trips at 15 ms) would leave a command gap. A real policy
  needs the next chunk computed aside while the current one plays. Not built.
- **`needs.items`** is not checked against the object library.
- **Hand state after a failure.** A failed or stopped receipt reports the `holding` the caller passed
  in. If a skill closed on something and then failed, that value is stale.
- **Health check cost.** The guard reads `robot.health()` every 10 ticks. Its cost on the real robot
  (a GDK call) was not measured.
- No manifest for a real skill exists; only test stubs.

## Requests to the arm/brain session

None of these files were edited. Each change keeps today's behaviour when no registry is given.

### (a) Wiring the registry into `ToolBox`

**`roplay/orchestrator/tools.py`**

1. `ToolBox.__init__`: add a last keyword `registry=None`. After the line
   `self.specs.update({k: ToolSpec(k, v) for k, v in self.actions.items()})` add:

   ```python
   self.registry = registry  # roplay.skills.registry.SkillRegistry; None: as before
   if registry is not None:
       emb = getattr(getattr(skills, "P", None), "embodiment_id", None)
       self.specs.update({k: v for k, v in registry.tool_specs(emb).items() if k not in self.specs})
   ```

2. `ToolBox._call`: directly before `if name in self.actions:` add:

   ```python
   if self.registry is not None and name in self.registry and name not in self.actions:
       return self._skill(name, spec, args)
   ```

   It sits after the existing argument loop, so missing arguments and `place` / `where` enums are
   already refused by the code that is there.

3. New method:

   ```python
   def _skill(self, name: str, spec: ToolSpec, args: Dict[str, str]) -> Receipt:
       if not hasattr(self.skills, "run_skill"):
           return self._refuse(name, args, f"Can't {name.replace('_', ' ')} yet (no skill for it). "
                                           f"Tell the {self.words['who']}.")
       objects = {}
       for a in spec.args:
           if a.kind == "item":
               o, why = self.world.resolve(args[a.name], self.skills.now())
               if o is None:
                   return self._refuse(name, args, why[0].upper() + why[1:] + ".")
               objects[a.name] = o
       return self.skills.run_skill(name, objects, args)
   ```

   `schemas()` needs no change: it already renders any `ToolSpec` in `self.specs`. `call()` already
   copies `data["holding"]` and `data["at"]` into the world.

4. Comment in the `Skills` Protocol, next to the `do(name)` line:
   `# optional: run_skill(name, objects, args) -> Receipt runs a registry skill`.

The test's `SkillToolBox` does the same from a subclass. It had to repeat the enum check, because a
subclass cannot insert a branch in the middle of `_call`.

**`roplay/sim/skills.py`** (`SimSkills`): one attribute and one method.

```python
registry = None  # class attribute: roplay.skills.registry.SkillRegistry, set by whoever builds the session

def run_skill(self, name, objects, args, real: bool = False, **kw) -> Receipt:
    if self.registry is None:
        return self._rc(name, "refused", f"No skill {name!r}.", self.r.now())
    r = self.registry.run(name, self.r, objects, args, real=real,
                          holding=self.held.item if self.held else None, doing=self._doing, **kw)
    if r.ok and "holding" in r.data:  # a skill that changes the hand says so in its receipt
        h = r.data["holding"]
        if h is None:
            self.held = None
        elif self.held is None or self.held.item != h:
            o = next(o for o in objects.values() if o.object_id == h)
            self._hold_from_now(h, r.data["arm"], o.extents, r.data["width_m"])
    return r
```

Contract this adds for skill authors: a skill that ends with something new in the hand returns
`data = {"holding": id, "arm": "right", "width_m": gap}`; one that empties it returns
`{"holding": None}`. Not decorated with `_receipt_on_error`: the registry already returns receipts.
Unsure: whether `_hold_from_now` (written for a mid-pick stop) is the right call on the real mirror.

### (b) A `monitor` safety mode for the real robot

What I found reading the code: `RealG2.servo` with no tube set already applies, on every tick, the
safe-range check, the 0.3 rad/s rule on the requested step (refused, +1 % rounding), the link-point
speed rule, the reflex, and through `g2common.Servo.send` the gate (PAUSE holds, STOP raises, a lost
heartbeat latches STOP). The dead-man and the one-mover lock are checked when a stream starts. The tube
is optional. So no change is needed in `motion_gate.py`, `safety.py` or `real_g2.py`. What is missing
is an entry point: `RehearsedSkills` moves the real arm only through `pick` after `rehearse_pick`.

**`roplay/runtime/g2/rehearsed.py`** (`RehearsedSkills`): one method.

```python
def run_skill(self, name, objects, args) -> Receipt:
    t0 = self.r.now()
    if self.registry is None or name not in self.registry:
        return self._rc(name, "refused", f"No skill {name!r}.", t0)
    m = self.registry.manifest(name)
    if m.safety.mode != "monitor":  # a rehearse-mode registry skill has no rehearsal path yet
        return self._rc(name, "refused", f"{name} needs a twin rehearsal I can't run for it yet. Nothing moved.", t0)
    if self.before_real is not None and (no := self.before_real()):
        return self._rc(name, "failed", f"Didn't start {name}: {no}. Nothing moved.", t0, stage="look",
                        data={"not_now": no})
    self._tube(None)  # no rehearsed path to stay near
    if self.on_stage is not None:
        self.on_stage("moving")
    return super().run_skill(name, objects, args, real=True, watches=[self._clear_watch(objects)])
```

and a clearance watch, for example from the existing `roplay.sim.rehearse.joint_path_gap` on the mirror:

```python
def _clear_watch(self, objects, margin_m: float = 0.02):
    from roplay.sim.rehearse import joint_path_gap
    def watch(names, q):
        now = dict(zip(names, self.r.commanded_positions(names), strict=True))
        gap = joint_path_gap(self.r, list(names), now, dict(zip(names, q, strict=True)), n=2)
        return None if gap >= margin_m else f"{gap * 1e3:.0f} mm from the scene (limit {margin_m * 1e3:.0f} mm)"
    return watch
```

Unsure, for the arm/brain session to decide: `joint_path_gap` counts the target item as scene, so a
grasping policy needs the item left out near contact; its cost per tick on the Thor is unmeasured
(the link-speed check's cost is in the safety receipt and could be the model); 20 mm is a placeholder,
not a measured number.

Optional, in `configs/library/actions/_guards.yaml`: a guard `skill_monitor` with code
`roplay/skills/registry.py:GuardedRobot.servo`, modes `[rehearse, monitor]`.

**What the monitor checks on every tick, before the command is sent** (`GuardedRobot.servo`; a
failure refuses that tick, ends the stream and returns `failed`, stage `monitor`):

1. The run is inside the manifest's time limit (counted in ticks and waits, so a PAUSE does not use it up).
2. The robot is healthy (every 10th tick).
3. Only the manifest's joints are commanded.
4. Every target is a finite number.
5. Safe joint ranges and the coupled limits (`position_violations`).
6. The step from the last requested target is within the cap (`step_violations`, 0.3 rad/s or the
   manifest's lower value). Over the cap is refused, never slowed.
7. The caller's watches (the clearance watch above).

Then the backend's own `servo` runs its checks as today. End-effector commands are checked for name,
finite value and range. `move_joints` and base moves are refused.

Before the run starts on the real robot: `real_ok` for this embodiment, `before_real()` (fresh look,
no pause since), dead-man and one-mover (existing, at stream start).

**What it cannot guarantee**

- **No collision check without the watch, and a weak one with it.** Inside the joint limits and under
  the cap, a policy can still drive the arm into the table, the bin, the robot's own body or a person.
  The watch only knows what the mirror holds: the last look, not something that arrived since.
- **No contact or force stop.** `ContactWatch` is logging only. Pressing down on the table at
  0.3 rad/s is not detected. Gripper squeeze is not bounded either; a gripper command runs to its end
  once sent.
- **No bound on where the arm goes.** A rehearsed run stays within a tube around a path the twin
  checked. Monitor mode has no path. The evidence for a policy is statistical (batch twin evals), not a
  pre-check of this run.
- **Stopping takes time.** The stop test's pass mark is a halt in under 400 ms; at the cap that is up
  to about 0.12 rad of joint travel after a stop is asked (0.3 rad/s x 0.4 s).
- **Refused is not recovered.** After a refusal the arm holds wherever it is, possibly holding an item
  over the table. Getting home from there is a separate, rehearsed recovery (as after an error today).
- **A PAUSE makes the chunk stale.** After RESUME, `RealG2` replays to the requested sample and the
  runner plays the rest of a chunk computed from an observation taken before the pause.
- **Policy inference time** (see Not built): a slow `act` leaves a command gap; the monitor does not
  prevent it.
- **The gate is a convenience stop.** A hung process checks nothing. The physical E-stop stays the
  real stop, as for every motion today.
- **It does not check the task.** A `done` receipt from a policy is the policy's own claim.

Because of the first three points, a `monitor` skill should not get `real_ok` for anything near a
person without the human review the brief already asks for.

### For the Robot-day queue (not added to `docs/roadmap.md`: not my file)

- Monitor-mode stub policy on the real arm, 5 runs of a 4 cm free-space move at 0.2 rad/s. Pass:
  safety receipt clean, zero refused commands, largest servo gap under 15 ms.
- The same with the policy asking 0.5 rad/s. Pass: receipt `failed`, stage `monitor`, zero ticks sent,
  arm did not move.
- PAUSE and STOP during a monitor run. Pass: arm halts in under 400 ms both times.
