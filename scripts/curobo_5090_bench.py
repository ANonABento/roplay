"""cuRobo on the 5090 vs today's planner, judged by our own gate (docs/research/landscape/curobo_5090_spec.md).

Three steps; `export` and `verify` need only this repo (CPU, any machine), `plan` needs cuRobo + CUDA:

    python scripts/curobo_5090_bench.py export [--out out/curobo]            # golden looks -> robot/world/legs
    python scripts/curobo_5090_bench.py plan   [--out out/curobo] [--repeats 20] [--dt 0.01]   # GPU
    python scripts/curobo_5090_bench.py verify [--out out/curobo]            # plans through our gate -> spec.json

export: each golden 12-05 look (tests/test_rehearsal_speed.py::LOOKS) rehearsed with split="carry"
(roplay.sim.curobo_export.export_look): robot_*.yml (one per gripper width), world.yml (+ meshes,
keepout.npz), legs.json (every free-space leg: start / goal joints, the skills' own path + its gate check,
the twin state at the leg start), spheres.json (the fitted spheres and their coverage of the twin).

plan: per leg, a joint-space plan start -> goal on the leg's robot config + the look's world (the item
being picked left out for the reach, as the gate lets the hand come to it; the held item left out of the
world for the carry and NOT attached yet -- our gate checks it), warm-up first, then `--repeats` timed
plans (torch.cuda.synchronize around each); the last plan's trajectory sampled at --dt -> plans.json.

verify: every successful plan through roplay.sim.gate_traj.TrajectoryGate (the stepped gate's rules and
gaps on the plan's samples, from the leg's own start state, the held item carried rigidly), its joint
speeds against the 0.3 rad/s cap; then the spec: success >= today's, >= 95 % of cuRobo plans pass our gate,
p95 plan time < 100 ms -> spec.json, PASS / FAIL per line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPEC = {"success_vs_today": ">=", "gate_pass_rate_min": 0.95, "p95_plan_ms_max": 100.0}


# --- export (CPU) -------------------------------------------------------------------------------------------
def cmd_export(a) -> None:
    from roplay.sim.curobo_export import export_look
    from tests.test_a1 import _snap_joints
    from tests.test_rehearsal_speed import LOOKS

    import os

    a1 = ROOT / "data" / "robot" / "a1"
    for look in a.looks or list(LOOKS):
        sf, item, jf, arm, probe = LOOKS[look]
        os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
        joints = _snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf else None
        out = Path(a.out) / look.replace("/", "__")
        s = export_look(a1 / sf, item, joints, arm, out)
        cov = s.pop("coverage")
        worst = max((v.get("under_max_m") or 0.0, k) for k, v in cov.items())
        print(f"{look}: rehearsal {'PASS' if s['rehearsal_ok'] else 'FAIL'} ({s['rehearsal_wall_s']} s), {s['legs']} legs, "
              f"world {s['world']}, worst sphere under-coverage {worst[0] * 1e3:.1f} mm ({worst[1]}) -> {out}", flush=True)


# --- plan (GPU) ---------------------------------------------------------------------------------------------
class Planner:
    """The installed cuRobo's motion planner for one robot config + world. v1's API (curobo.wrap.reacher.
    motion_gen) is what this is written against; cuRobo v2 (v0.8+, the Apache-2.0 one to use) renamed it
    (MotionPlanner, warmup, plan_pose / plan_grasp; its joint-space call and config loader were not
    confirmed on 12-06): if neither import works, this prints what the installed package offers -- fill
    in _init_v2 / _plan_v2 from its examples (examples/getting_started) and rerun."""

    def __init__(self, robot_cfg: dict, world_cfg: dict, dt: float, act_dist: float):
        self.dt = dt
        try:
            self._init_v1(robot_cfg, world_cfg, act_dist)
            self.api = "v1"
        except ImportError:
            self._init_v2(robot_cfg, world_cfg, act_dist)
            self.api = "v2"

    def _init_v1(self, robot_cfg, world_cfg, act_dist):
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

        cfg = MotionGenConfig.load_from_robot_config(robot_cfg, world_cfg, interpolation_dt=self.dt,
                                                     collision_activation_distance=act_dist,
                                                     use_cuda_graph=True)
        self.mg = MotionGen(cfg)
        self.mg.warmup()
        self.plan_cfg = MotionGenPlanConfig(max_attempts=4, enable_graph=True)

    def _init_v2(self, robot_cfg, world_cfg, act_dist):
        import curobo

        try:
            from curobo.motion_planner import MotionPlanner  # noqa: F401  (v2's name, per its docs)
        except ImportError:
            pass
        mods = [m for m in dir(curobo) if not m.startswith("_")]
        raise NotImplementedError(f"cuRobo {getattr(curobo, '__version__', '?')}: neither v1's MotionGen nor a known v2 "
                                  f"entry point; fill in Planner._init_v2/_plan_v2 (curobo exports: {mods})")

    def plan(self, start, goal):
        """(ok, [[q...]...] sampled at dt, solve ms)."""
        import torch
        from curobo.types.robot import JointState

        s = JointState.from_position(torch.tensor([start], device="cuda", dtype=torch.float32))
        g = JointState.from_position(torch.tensor([goal], device="cuda", dtype=torch.float32))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.mg.plan_single_js(s, g, self.plan_cfg)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        ok = bool(res.success.item())
        q = res.get_interpolated_plan().position.cpu().numpy().tolist() if ok else []
        return ok, q, ms


def cmd_plan(a) -> None:
    import numpy as np
    import yaml

    for d in sorted(Path(a.out).iterdir()):
        if not (d / "legs.json").exists():
            continue
        legs = json.loads((d / "legs.json").read_text())["legs"]
        world0 = yaml.safe_load((d / "world.yml").read_text())
        for kind in ("mesh",):
            for v in (world0.get(kind) or {}).values():
                v["file_path"] = str(d / v["file_path"])
        planners, out = {}, []
        item = json.loads((d / "legs.json").read_text())["summary"]["item"]
        if a.dry_run:  # no cuRobo: the skills' own paths as the "plans" (checks export -> verify end to end)
            for leg in legs:
                sp = leg["skills_path"]
                out.append({"k": leg["k"], "stage": leg["stage"], "ok": True, "plan_ms": [0.0], "dt": None,
                            "t": sp["t"], "joint_names": sp["joint_names"], "q": sp["q"],
                            "skills_duration_s": leg["duration_s"]})
            (d / "plans.json").write_text(json.dumps({"api": "dry-run (the skills' own paths)", "plans": out}))
            print(f"{d.name}: {len(out)} dry-run plans")
            continue
        for leg in legs:
            world = json.loads(json.dumps(world0))
            if leg["stage"] in ("pick:reach",) or leg["held"]:
                for k in world:
                    world[k].pop(item, None)  # (the item being picked / carried: see the module doc)
            if a.locked_as_world:  # the links that don't move as exact world meshes, not fitted spheres
                wl = yaml.safe_load((d / leg["world_locked"]).read_text()) or {}
                for kind, objs in wl.items():
                    for v in objs.values():
                        if "file_path" in v:
                            v["file_path"] = str(d / v["file_path"])
                    world.setdefault(kind, {}).update(objs)
            key = (leg["robot_cfg"], leg["stage"] == "pick:reach" or bool(leg["held"]),
                   leg["world_locked"] if a.locked_as_world else None)
            if key not in planners:
                t0 = time.perf_counter()
                rc = yaml.safe_load((d / leg["robot_cfg"]).read_text())
                if a.locked_as_world:
                    kin = rc["robot_cfg"]["kinematics"]
                    mv = tuple(leg["moving_links"])
                    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if n.startswith(mv)]
                    kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if n.startswith(mv)}
                planners[key] = Planner(rc, world, a.dt, a.act_dist)
                print(f"{d.name}: planner {key} warm in {time.perf_counter() - t0:.1f} s ({planners[key].api})", flush=True)
            p = planners[key]
            names = leg["skills_path"]["joint_names"]
            start, goal = [leg["start"][j] for j in names], [leg["goal"][j] for j in names]
            times, ok, q = [], False, []
            for _ in range(a.repeats):
                ok, q, ms = p.plan(start, goal)
                times.append(ms)
            out.append({"k": leg["k"], "stage": leg["stage"], "ok": ok, "plan_ms": times, "dt": a.dt,
                        "joint_names": names, "q": q, "skills_duration_s": leg["duration_s"]})
            print(f"  leg {leg['k']} {leg['stage']}: {'ok' if ok else 'FAILED'} median {np.median(times):.1f} ms "
                  f"p95 {np.percentile(times, 95):.1f} ms, {len(q)} samples", flush=True)
        (d / "plans.json").write_text(json.dumps({"api": next(iter(planners.values())).api if planners else None,
                                                  "plans": out}))


# --- verify (CPU) -------------------------------------------------------------------------------------------
def cmd_verify(a) -> None:
    import numpy as np

    from roplay.embodiment.profile import load_profile
    from roplay.sim.gate_traj import TrajectoryGate
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    P = load_profile("agibot_g2_omnipicker")
    cap = P.control.max_joint_vel_rad_s
    rows, today_ok, curobo_ok, n_legs, times = [], 0, 0, 0, []
    looks = {}
    for d in sorted(Path(a.out).iterdir()):
        if not (d / "plans.json").exists():
            continue
        L = json.loads((d / "legs.json").read_text())
        plans = {p["k"]: p for p in json.loads((d / "plans.json").read_text())["plans"]}
        s = L["summary"]
        meas = load(s["scene"])
        r = SimRobot(scene=to_scene(meas), start_joints=s["start_joints"], sensor_noise=False)
        ko = _keepout(meas, r)
        tg = TrajectoryGate(r.m, item=s["item"], keepout=ko, start_qpos=np.array(L["start_qpos"]))
        look_ok = True
        for leg in L["legs"]:
            p = plans.get(leg["k"])
            n_legs += 1
            today_ok += bool(leg["skills_gate"]["ok"])
            row = {"look": d.name, "k": leg["k"], "stage": leg["stage"], "today_gate_ok": leg["skills_gate"]["ok"],
                   "curobo_ok": bool(p and p["ok"])}
            if p and p["ok"]:
                curobo_ok += 1
                times += p["plan_ms"][1:] or p["plan_ms"]  # (the first after warm-up aside)
                names = p["joint_names"]
                ts = p.get("t") or [k * p["dt"] for k in range(len(p["q"]))]
                st = leg["skills_path"]["stage"]
                samples = [(t, dict(zip(names, q)), st[min(k, len(st) - 1)] if p.get("t") else st[0])
                           for k, (t, q) in enumerate(zip(ts, p["q"]))]
                held = (leg["held"]["item"], leg["held"]["arm"]) if leg["held"] else None
                chk = tg.check_leg(np.array(leg["qpos0"]), samples, held=held, phase=leg["phase"])
                Q, T = np.array(p["q"]), np.array(ts)
                dT = np.maximum(np.diff(T), 1e-9)
                vmax = float((np.abs(np.diff(Q, axis=0)).max(1) / dT).max()) if len(Q) > 1 else 0.0
                row.update(gate_ok=chk["ok"], violations=chk["violations"][:3], vmax_rad_s=round(vmax, 3),
                           over_cap=vmax > cap + 1e-3, duration_s=round(float(T[-1] - T[0]), 2),
                           skills_duration_s=leg["duration_s"],
                           min_world_m=chk["min_world_m"], min_unseen_m=chk["min_unseen_m"])
            look_ok &= bool(row.get("gate_ok"))
            rows.append(row)
        looks[d.name] = {"today_rehearsal_ok": s["rehearsal_ok"], "curobo_all_legs_pass_gate": look_ok}
    passed = [r for r in rows if r.get("gate_ok")]
    p95 = float(np.percentile(times, 95)) if times else None
    spec = {
        "success": {"today_legs_pass_gate": today_ok, "curobo_legs_planned": curobo_ok,
                    "curobo_legs_pass_gate": len(passed), "legs": n_legs,
                    "PASS": len(passed) >= today_ok and all(v["curobo_all_legs_pass_gate"] for v in looks.values()
                                                            if v["today_rehearsal_ok"])},
        "gate_pass_rate": {"value": round(len(passed) / curobo_ok, 3) if curobo_ok else None,
                           "min": SPEC["gate_pass_rate_min"],
                           "PASS": bool(curobo_ok) and len(passed) / curobo_ok >= SPEC["gate_pass_rate_min"]},
        "p95_plan_ms": {"value": round(p95, 1) if p95 is not None else None, "p50": round(float(np.median(times)), 1) if times else None,
                        "max": SPEC["p95_plan_ms_max"], "PASS": p95 is not None and p95 < SPEC["p95_plan_ms_max"]},
        "speed_cap": {"over_cap_legs": sum(bool(r.get("over_cap")) for r in rows), "cap_rad_s": cap,
                      "note": "info: the real run re-times to the cap anyway (timing.py / TOPP-RA)"},
        "looks": looks}
    spec["PASS"] = all(spec[k]["PASS"] for k in ("success", "gate_pass_rate", "p95_plan_ms"))
    Path(a.out, "spec.json").write_text(json.dumps({"spec": spec, "legs": rows}, indent=1, default=str))
    print(json.dumps(spec, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("export", "plan", "verify"))
    ap.add_argument("--out", default=str(ROOT / "out" / "curobo"))
    ap.add_argument("--looks", nargs="*")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.01, help="s between plan samples (the servo's 100 Hz)")
    ap.add_argument("--act-dist", type=float, default=0.02, help="m: cuRobo's world activation distance (= REHEARSE_GAP)")
    ap.add_argument("--dry-run", action="store_true", help="plan: no cuRobo, the skills' own paths as the plans")
    ap.add_argument("--spheres-for-locked", dest="locked_as_world", action="store_false",
                    help="check the torso / head / other arm by their fitted spheres (self-collision) instead of "
                         "as exact world meshes (default: world meshes, the planned arm's spheres only)")
    a = ap.parse_args()
    {"export": cmd_export, "plan": cmd_plan, "verify": cmd_verify}[a.step](a)


if __name__ == "__main__":
    main()
