"""The skill registry (Track E, docs/research/skill_factory.md): manifests from a folder -> decider tools ->
a guarded run. A scripted stub and a closed-loop stub policy, on the fake robot and (cheaply) the twin."""

import sys
import textwrap

import pytest
import yaml

from roplay.embodiment import load_profile
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.robot import FakeRobot, Interrupted, SafetyViolation
from roplay.skills import load_library
from roplay.skills.manifest import ManifestError, SkillManifest, parse_manifest
from roplay.skills.registry import GuardedRobot, MonitorRefused, SkillRegistry
from roplay.storage.schemas import PerceivedObject, Receipt

P = load_profile("agibot_g2_omnipicker")
ARM = P.arms["right"].joints
EE = P.arms["right"].end_effector
RATE = P.control.joint_servo_rate_hz
STUBS = "stub_skill_code"  # the stub skills' module: written to a tmp folder, imported only when a skill runs

STUB_CODE = '''
import numpy as np
from roplay.skills.manifest import ActionChunk


class Nudge:
    """Scripted: open the hand, turn the arm's first joint by `rad` at `speed`, in two stages."""
    def __init__(self, manifest, rad=0.04, speed=0.2):
        self.rad, self.speed = rad, speed

    def run(self, ctx):
        r, joints = ctx.robot, ctx.robot.joints
        rate = r.profile.control.joint_servo_rate_hz
        ee = ctx.manifest.commands.end_effectors[0]
        ctx.doing("open")
        r.command_end_effector(ee, [r.profile.end_effectors[ee].open_command])
        q = r.commanded_positions(joints)
        for stage in ("reach", "back"):
            ctx.doing(stage)
            sign = 1.0 if stage == "reach" else -1.0
            for _ in range(round(self.rad / self.speed * rate)):
                q[0] += sign * self.speed / rate
                r.servo(joints, q)
        r.end_servo()
        return ctx.receipt("done", f"Nudged {ctx.objects['item'].object_id}.", moved_rad=self.rad)


class Sneaky(Nudge):
    def run(self, ctx):
        ctx.robot.move_joints(ctx.robot.joints[:1], [0.1], 0.2)


class Crashes(Nudge):
    def run(self, ctx):
        raise ZeroDivisionError("oops")


class StubPolicy:
    """Closed loop: each call returns `horizon` targets moving joint 0 by `step` rad per action; done after
    `calls` calls. Records what it saw."""
    def __init__(self, manifest):
        self.h, self.step, self.calls, self.seen = manifest.policy.horizon, 0.02, 3, []

    def reset(self, ctx):
        self.joints, self.seen = list(ctx.robot.joints), []

    def act(self, obs):
        self.seen.append(obs)
        q0 = np.array([obs.commanded[j] for j in self.joints])
        q = np.tile(q0, (self.h, 1))
        q[:, 0] += self.step * np.arange(1, self.h + 1)
        done = len(self.seen) >= self.calls
        return ActionChunk(self.joints, q[:2] if done else q, done=done, say="Policy finished.", data={"calls": len(self.seen)})
'''


def manifest(name="nudge", **over):
    m = {
        "name": name, "version": "test", "summary": "Nudge an item a little (a test skill).",
        "args": [{"name": "item", "kind": "item", "desc": "item id or word"}],
        "kind": "scripted", "entry": f"{STUBS}:Nudge",
        "needs": {"cameras": ["head_color"], "hand": "empty"},
        "safety": {"mode": "rehearse", "guards": ["motion_gate", "speed_cap", "joint_limits"]},
        "commands": {"joints": ["arm:right"], "end_effectors": [EE], "timeout_s": 10},
        "verified_embodiments": {P.embodiment_id: {"note": "stub: nothing measured"}},
        "provenance": {"job": "handwritten", "note": "test stub"},
    }
    m.update(over)
    return m


def policy_manifest(**over):
    return manifest("stub_policy", **{
        "kind": "policy", "entry": f"{STUBS}:StubPolicy", "weights": "none (stub)",
        "summary": "Move by a stub policy (a test skill).", "args": [],
        "safety": {"mode": "monitor", "guards": ["motion_gate", "speed_cap", "joint_limits"]},
        "policy": {"rate_hz": 10, "horizon": 8, "execute": 4}, **over})


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A config folder with two manifests, and the stub code on the path (not imported)."""
    code = tmp_path / "code"
    code.mkdir()
    (code / f"{STUBS}.py").write_text(textwrap.dedent(STUB_CODE))
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.delitem(sys.modules, STUBS, raising=False)
    d = tmp_path / "skill_manifests"
    d.mkdir()
    (d / "nudge.yaml").write_text(yaml.safe_dump(manifest()))
    (d / "stub_policy.yaml").write_text(yaml.safe_dump(policy_manifest()))
    yield d
    sys.modules.pop(STUBS, None)


def fake():
    return FakeRobot(P, start={ARM[3]: -0.5})


class ReflexFake(FakeRobot):
    """A fake robot with the twin's reflex hook: `reflex(now)` giving a reason holds and raises Interrupted."""
    reflex = None

    def servo(self, names, positions):
        if self.reflex is not None and (why := self.reflex(self.now())):
            self.end_servo()
            raise Interrupted(why, self.now())
        super().servo(names, positions)


def cup(station="table"):
    return PerceivedObject(object_id="cup_0", label="cup", station=station, pose=(0.5, 0.0, 0.8, 0.0),
                           extents=(0.07, 0.07, 0.1), shape="cylinder")


# --- a TEST toolbox: what the requested ToolBox change would do (docs/research/skill_factory.md) -----------
class RobotSkills:
    """The least a Skills backend needs here: a robot, a clock, and `run_skill` (the hook asked of SimSkills)."""

    def __init__(self, robot, registry):
        self.r, self.registry, self.activity, self.held = robot, registry, "", None

    def now(self):
        return self.r.now()

    def wait(self, dt):
        self.r.wait(dt)

    def _doing(self, what):
        self.activity = what

    def run_skill(self, name, objects, args):
        return self.registry.run(name, self.r, objects, args, holding=None, doing=self._doing)


class SkillToolBox(ToolBox):
    def __init__(self, world, skills, registry, **kw):
        super().__init__(world, skills, **kw)
        self.registry = registry
        self.specs.update({k: v for k, v in registry.tool_specs(skills.r.profile.embodiment_id).items()
                           if k not in self.specs})

    def _call(self, name, args):
        if name in self.registry and name not in self.actions:
            objects = {}
            for a in self.specs[name].args:
                if a.name not in args:
                    return self._refuse(name, args, f"{name} needs {a.name!r}.")
                ch = self.choices(a.kind)  # (the base _call's own check; in the real change it runs first as is)
                if ch is not None and a.kind != "item" and args[a.name] not in ch:
                    return self._refuse(name, args, f"No {a.kind} {args[a.name]!r}. Choose: {', '.join(ch)}.")
                if a.kind == "item":
                    o, why = self.world.resolve(args[a.name], self.skills.now())
                    if o is None:
                        return self._refuse(name, args, why[0].upper() + why[1:] + ".")
                    objects[a.name] = o
            return self.skills.run_skill(name, objects, args)
        return super()._call(name, args)


def toolbox(folder, robot=None):
    reg = SkillRegistry.load(folder)
    sk = RobotSkills(robot or fake(), reg)
    w = WorldState(["table", "bin"], load_all()["rookie"], load_library())
    w.see([cup()], sk.now(), "table")
    w.at = "table"
    return SkillToolBox(w, sk, reg), sk, reg


# --- loading + listing --------------------------------------------------------------------------------------
def test_loads_the_folder_without_importing_any_skill_code(folder):
    reg = SkillRegistry.load(folder)
    assert reg.names() == ["nudge", "stub_policy"]
    assert STUBS not in sys.modules and not reg.loaded("nudge") and not reg.loaded("stub_policy")
    m = reg.manifest("stub_policy")
    assert (m.kind, m.safety.mode, m.policy.rate_hz, m.provenance.job) == ("policy", "monitor", 10, "handwritten")
    assert reg.manifest("nudge").safety.mode == "rehearse"
    assert len(SkillRegistry.load(folder / "nowhere")) == 0  # no folder yet: an empty registry


def test_the_briefs_word_rehearsed_is_the_librarys_rehearse():
    m = parse_manifest(manifest(safety={"mode": "rehearsed"}))
    assert isinstance(m, SkillManifest) and m.safety.mode == "rehearse"


def test_skill_shows_up_in_the_toolbox_schemas(folder):
    tb, _, reg = toolbox(folder)
    by_name = {s["function"]["name"]: s for s in tb.schemas()}
    assert {"nudge", "stub_policy", "pick", "fetch"} <= set(by_name)
    assert by_name["nudge"] == {"type": "function", "function": {
        "name": "nudge", "description": "Nudge an item a little (a test skill).", "parameters": {
            "type": "object", "properties": {"item": {"type": "string", "description": "item id or word"}},
            "required": ["item"]}}}
    assert by_name["stub_policy"]["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}
    # the registry's own schemas are the same dicts the toolbox makes for those tools
    assert reg.schemas(tb.choices) == [by_name["nudge"], by_name["stub_policy"]]
    assert reg.tool_specs("some_other_robot") == {}  # a robot it isn't verified on is not offered it


def test_place_arguments_get_the_toolboxes_enum(folder):
    (folder / "nudge_at.yaml").write_text(yaml.safe_dump(manifest(
        "nudge_at", args=[{"name": "item", "kind": "item", "desc": "item"}, {"name": "to", "kind": "place", "desc": "where"}])))
    tb, _, reg = toolbox(folder)
    props = {s["function"]["name"]: s for s in tb.schemas()}["nudge_at"]["function"]["parameters"]["properties"]
    assert props["to"]["enum"] == ["table", "bin"] and "enum" not in props["item"]
    assert tb.call("nudge_at", {"item": "cup", "to": "moon"}).status == "refused"  # the toolbox's own enum check


# --- running ------------------------------------------------------------------------------------------------
def test_scripted_skill_runs_on_the_fake_robot_through_the_toolbox(folder):
    tb, sk, reg = toolbox(folder)
    q0 = sk.r.joint_positions(ARM)
    r = tb.call("nudge", {"item": "cup"})
    assert isinstance(r, Receipt) and r.ok, r.say
    assert (r.tool, r.say, r.args) == ("nudge", "Nudged cup_0.", {"item": "cup"})
    assert r.t_end - r.t_start == pytest.approx(0.4, abs=0.02)  # 2 x 0.04 rad at 0.2 rad/s
    assert reg.loaded("nudge") and STUBS in sys.modules
    assert sk.r.joint_positions(ARM) == pytest.approx(q0, abs=1e-9)  # out and back
    assert len(sk.r.entries("servo")) == 40 and len(sk.r.entries("end_effector")) == 1
    mon = r.data["monitor"]
    assert mon["ticks"] == 40 and mon["refused"] is None
    assert mon["top_speed_rad_s"] == pytest.approx(0.2, abs=1e-6) and mon["cap_rad_s"] == 0.3
    assert r.data["skill"] == {"name": "nudge", "version": "test", "kind": "scripted", "safety_mode": "rehearse",
                               "job": "handwritten"}
    assert tb.log[-1] is r and sk.activity == "" and not sk.r.health()


def test_interrupted_run_returns_stopped(folder):
    robot = ReflexFake(P, start={ARM[3]: -0.5})
    tb, sk, _ = toolbox(folder, robot)
    seen = []
    sk._doing = lambda what: seen.append(what)
    robot.reflex = lambda now: "customer spoke" if now >= 0.3 else None  # during the way back
    r = tb.call("nudge", {"item": "cup"})
    assert r.status == "stopped" and r.stage == "back", r.say
    assert "customer spoke" in r.say and "holding still" in r.say
    assert r.data["stopped_during"] == "nudge:back:cup_0" and r.data["held_at"] == pytest.approx(0.3, abs=0.02)
    assert seen == ["nudge:open:cup_0", "nudge:reach:cup_0", "nudge:back:cup_0", ""]
    assert 20 < len(robot.entries("servo")) < 40 and not robot.health()
    assert robot.entries("end_servo")  # the stream ended: the joints hold their last target


def test_unknown_word_or_missing_argument_is_refused_and_nothing_moves(folder):
    tb, sk, _ = toolbox(folder)
    assert tb.call("nudge", {"item": "unicorn"}).status == "refused"
    assert tb.call("nudge", {}).status == "refused"
    assert not sk.r.entries("servo")


def test_refused_before_anything_moves_or_loads(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    run = lambda name="nudge", **kw: reg.run(name, robot, {"item": cup()}, {"item": "cup"}, **kw)  # noqa: E731
    assert "No skill 'fly'" in run("fly").say
    assert "empty hand" in run(holding="cup_1").say
    assert "twin rehearsal" in run(real=True).say  # rehearse mode on the real robot: a passed rehearsal first
    assert "twin rehearsal" in run(real=True, rehearsal={"ok": False}).say
    assert "not cleared for the real robot" in reg.run("stub_policy", robot, real=True).say  # monitor: real_ok
    assert "look first" in reg.run("nudge", robot, {}, {"item": "cup"}).say
    assert all(r.status == "refused" for r in (run("fly"), run(holding="x"), run(real=True)))
    assert not robot.log and STUBS not in sys.modules
    assert run(real=True, rehearsal={"ok": True}).ok  # ... and with a passed rehearsal it runs


def test_not_offered_or_run_on_an_embodiment_it_is_not_verified_on(folder):
    reg = SkillRegistry([parse_manifest(manifest(verified_embodiments={"other_robot": {}}))])
    r = reg.run("nudge", fake(), {"item": cup()}, {"item": "cup"})
    assert r.status == "refused" and "not verified on agibot_g2_omnipicker" in r.say


def test_a_skill_that_crashes_or_wont_load_is_a_failed_receipt(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    reg.register(parse_manifest(manifest("crashes", entry=f"{STUBS}:Crashes")))
    reg.register(parse_manifest(manifest("missing", entry="no_such_module_xyz:Thing")))
    r = reg.run("crashes", robot, {"item": cup()}, {"item": "cup"})
    assert (r.status, r.stage) == ("failed", "error") and "ZeroDivisionError: oops" in r.say
    r = reg.run("missing", robot, {"item": cup()}, {"item": "cup"})
    assert (r.status, r.stage) == ("failed", "load") and "Nothing moved" in r.say


# --- the guard ----------------------------------------------------------------------------------------------
def test_guard_refuses_what_a_skill_may_not_command(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    reg.register(parse_manifest(manifest("sneaky", entry=f"{STUBS}:Sneaky")))
    r = reg.run("sneaky", robot, {"item": cup()}, {"item": "cup"})
    assert (r.status, r.stage) == ("failed", "monitor") and "move_joints is not allowed" in r.say
    assert not robot.entries("move_joints")

    g = GuardedRobot(robot, reg.manifest("nudge"))
    q = g.commanded_positions(ARM)
    with pytest.raises(MonitorRefused, match="not in the manifest"):
        g.servo([P.arms["left"].joints[0]], [0.0])
    with pytest.raises(MonitorRefused, match="more than 0.3 rad/s"):
        g.servo(ARM, [q[0] + 0.004] + q[1:])  # 0.4 rad/s
    with pytest.raises(MonitorRefused, match="outside safe range"):
        g.servo([ARM[3]], [0.5])
    with pytest.raises(MonitorRefused, match="not a finite number"):
        g.servo(ARM, [float("nan")] + q[1:])
    with pytest.raises(MonitorRefused, match="not in the manifest"):
        g.command_end_effector(P.arms["left"].end_effector, [0.0])
    with pytest.raises(AttributeError, match="can't use robot.advance"):
        g.advance(1.0)
    # every one was refused BEFORE it reached the robot: no command logged, no fault latched
    assert not robot.entries("servo") and not robot.entries("end_effector") and not robot.health()
    g = GuardedRobot(robot, reg.manifest("nudge"), watches=[lambda names, q: "too close to the table"])
    with pytest.raises(MonitorRefused, match="too close to the table"):
        g.servo(ARM, q)


def test_time_limit_ends_a_run(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    reg.register(parse_manifest(manifest("short", commands={"joints": ["arm:right"], "end_effectors": [EE], "timeout_s": 0.25})))
    r = reg.run("short", robot, {"item": cup()}, {"item": "cup"})
    assert (r.status, r.stage) == ("failed", "monitor") and "time limit" in r.say
    assert r.data["monitor"]["ticks"] == 26 and robot.entries("end_servo")


def test_safety_violation_from_the_robot_still_goes_up(folder):
    class Broken(FakeRobot):
        def servo(self, names, positions):
            raise SafetyViolation("hal refused")

    reg = SkillRegistry.load(folder)
    with pytest.raises(SafetyViolation):
        reg.run("nudge", Broken(P, start={ARM[3]: -0.5}), {"item": cup()}, {"item": "cup"})


# --- a closed-loop policy -----------------------------------------------------------------------------------
def test_policy_runs_closed_loop_at_its_rate_and_loads_on_first_run(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    q0 = robot.joint_positions(ARM)[0]
    assert STUBS not in sys.modules
    r = reg.run("stub_policy", robot)
    assert r.ok and r.say == "Policy finished." and r.data["calls"] == 3
    pol = reg._impl["stub_policy"]()
    # 3 observations; 4 of 8 targets run per chunk, then the last chunk's 2: 10 actions = 100 servo ticks
    assert [o.t for o in pol.seen] == pytest.approx([0.0, 0.4, 0.8], abs=0.011)
    assert set(pol.seen[0].frames) == {"head_color"} and set(pol.seen[0].joints) == set(ARM)
    assert len(robot.entries("servo")) == 100 and r.data["monitor"]["ticks"] == 100
    assert robot.joint_positions(ARM)[0] == pytest.approx(q0 + 10 * 0.02)
    assert r.data["monitor"]["top_speed_rad_s"] == pytest.approx(0.2, abs=1e-6)  # 0.02 rad per 0.1 s
    steps = [e.data["q"][ARM[0]] for e in robot.entries("servo")]
    assert max(b - a for a, b in zip([q0] + steps, steps)) == pytest.approx(0.002, abs=1e-9)  # spread over the ticks
    assert reg.run("stub_policy", robot).ok and reg._impl["stub_policy"]() is pol  # loaded once


def test_policy_over_the_cap_is_refused_not_slowed(folder):
    reg, robot = SkillRegistry.load(folder), fake()
    assert reg.run("stub_policy", robot).ok
    reg._impl["stub_policy"]().step = 0.05  # 0.5 rad/s
    n, q = len(robot.entries("servo")), robot.joint_positions(ARM)
    r = reg.run("stub_policy", robot)
    assert (r.status, r.stage) == ("failed", "monitor") and "more than 0.3 rad/s" in r.say
    assert len(robot.entries("servo")) == n and robot.joint_positions(ARM) == q  # not one tick of it was sent
    assert not robot.health()  # refused by the guard, before the robot's own check would have faulted it


def test_policy_rate_must_not_exceed_the_servo_rate(folder):
    # (until 12-07 a rate had to divide the servo rate; now chunk steps are placed on the ticks by time, so 30 Hz
    # runs: tests/test_factory_student.py)
    reg = SkillRegistry([parse_manifest(policy_manifest(policy={"rate_hz": 200, "horizon": 8, "execute": 4}))])
    r = reg.run("stub_policy", fake())
    assert r.status == "refused" and "faster than the servo rate" in r.say
    reg = SkillRegistry([parse_manifest(policy_manifest(policy={"rate_hz": 30, "horizon": 8, "execute": 4}))])
    reg._impl["stub_policy"]().step = 0.006  # 0.18 rad/s at 30 Hz
    robot = fake()
    r = reg.run("stub_policy", robot)
    assert r.ok, r.say
    assert len(robot.entries("servo")) == 34  # 10 actions at 30 Hz = 0.333 s: until the tick that reaches it


# --- bad manifests ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("change, says", [
    ({"safety": {"mode": "yolo"}}, "safety.mode: Input should be 'rehearse' or 'monitor' (got 'yolo')"),
    ({"colour": "red"}, "colour: Extra inputs are not permitted"),
    ({"name": "Nudge It"}, "name 'Nudge It': lower case letters"),
    ({"entry": "just_a_module"}, "entry 'just_a_module' is not 'module:attr'"),
    ({"commands": {"joints": [], "timeout_s": 5}}, "commands.joints"),
    ({"verified_embodiments": {}}, "verified_embodiments"),
    ({"kind": "policy"}, "a 'policy' skill has a policy: block"),
    ({"args": [{"name": "item", "kind": "spaceship", "desc": "x"}]}, "args.0.kind"),
])
def test_bad_manifest_is_rejected_with_a_clear_message(tmp_path, change, says):
    (tmp_path / "nudge.yaml").write_text(yaml.safe_dump(manifest(**change)))
    with pytest.raises(ManifestError) as e:
        SkillRegistry.load(tmp_path)
    assert str(tmp_path / "nudge.yaml") in str(e.value) and "bad skill manifest" in str(e.value)
    assert says in str(e.value), str(e.value)


def test_bad_manifests_the_registry_catches(tmp_path):
    for m, says in [(dict(policy_manifest(), safety={"mode": "rehearse"}), "its safety mode is 'monitor'"),
                    (dict(manifest(), provenance=None), "provenance")]:
        with pytest.raises(ManifestError, match=says):
            parse_manifest(m)
    with pytest.raises(ManifestError, match="provenance: Field required"):
        parse_manifest({k: v for k, v in manifest().items() if k != "provenance"})
    with pytest.raises(ManifestError, match="one of the toolbox's own tools"):
        SkillRegistry([parse_manifest(manifest("pick"))])
    with pytest.raises(ManifestError, match="duplicate skill name"):
        SkillRegistry([parse_manifest(manifest()), parse_manifest(manifest())])
    with pytest.raises(ManifestError, match="twin_rehearsal"):  # a rehearse-only guard on a monitor skill
        SkillRegistry([parse_manifest(policy_manifest(safety={"mode": "monitor", "guards": ["twin_rehearsal"]}))])
    (tmp_path / "other.yaml").write_text(yaml.safe_dump(manifest()))
    with pytest.raises(ManifestError, match="!= file name 'other'"):
        SkillRegistry.load(tmp_path)


# --- the twin (cheap: one arm joint, 0.4 s of motion) -------------------------------------------------------
def twin():
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.sim.robot import SimRobot

    return SimRobot(0, "demo_booth", start="counter")


def test_scripted_skill_runs_in_the_twin_and_returns_a_receipt(folder):
    robot, reg = twin(), SkillRegistry.load(folder)
    q0 = robot.joint_positions(ARM)
    r = reg.run("nudge", robot, {"item": cup()}, {"item": "cup"})
    assert r.ok and r.data["monitor"]["ticks"] == 40, r.say
    assert r.t_end - r.t_start == pytest.approx(0.4, abs=0.25)  # + the gripper opening, if the twin waits for it
    robot.advance(0.5)
    assert robot.joint_positions(ARM) == pytest.approx(q0, abs=0.01) and not robot.health()


def test_reflex_hold_in_the_twin_returns_stopped(folder):
    robot, reg = twin(), SkillRegistry.load(folder)
    t0 = robot.now()
    robot.reflex = lambda now: "customer spoke" if now - t0 >= 0.1 else None
    r = reg.run("stub_policy", robot)
    assert r.status == "stopped" and r.stage == "policy" and "customer spoke" in r.say
    assert r.data["stopped_during"] == "stub_policy:policy:" and not robot.health()
