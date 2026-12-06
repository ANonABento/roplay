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
SHOULDER = ("arm_r_link1", "arm_r_link2", "arm_l_link1", "arm_l_link2")  # = roplay.sim.gate._klass's _SHOULDER


def _pf(a, kind: str = "plans") -> str:
    """plans.json / spec.json, or plans_<tag>.json / spec_<tag>.json with --tag (configurations side by side)."""
    return f"{kind}_{a.tag}.json" if getattr(a, "tag", None) else f"{kind}.json"


def _mins(book: dict):
    """A leg's per-stage smallest clearance -> (m, pair) of the smallest, or None."""
    if not book:
        return None
    st, v = min(book.items(), key=lambda kv: kv[1]["m"])
    return [v["m"], v["pair"]]


def cmd_relock(a) -> None:
    from roplay.sim.curobo_export import relock

    for d in sorted(Path(a.out).iterdir()):
        if not (d / "legs.json").exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        notes = relock(d, erode=a.erode)
        print(f"{d.name}: locked links rewritten, {notes}", flush=True)


# --- export (CPU) -------------------------------------------------------------------------------------------
def cmd_export(a) -> None:
    from roplay.sim.curobo_export import export_look
    from tests.test_a1 import _snap_joints
    from tests.test_rehearsal_speed import LOOKS

    import os

    a1 = ROOT / "data" / "robot" / "a1"
    table = dict(LOOKS)
    if a.looks_file:  # random tabletops (scripts/curobo_random_looks.py): {look: {scene, item, joints, arm}}
        table = {k: (v["scene"], v["item"], v["joints"], v["arm"], False)
                 for k, v in json.loads(Path(a.looks_file).read_text())["looks"].items()}
    for look in a.looks or list(table):
        sf, item, jf, arm, probe = table[look]
        os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
        joints = _snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf else None
        out = Path(a.out) / look.replace("/", "__")
        if (out / "legs.json").exists() and a.skip_done:
            continue
        try:
            s = export_look(a1 / sf, item, joints, arm, out)
        except Exception as e:  # (a scene the rehearsal can't set up: reported, the rest go on)
            print(f"{look}: export FAILED {type(e).__name__}: {e}", flush=True)
            continue
        cov = s.pop("coverage")
        worst = max((v.get("under_max_m") or 0.0, k) for k, v in cov.items())
        print(f"{look}: rehearsal {'PASS' if s['rehearsal_ok'] else 'FAIL'} ({s['rehearsal_wall_s']} s), {s['legs']} legs, "
              f"world {s['world']}, worst sphere under-coverage {worst[0] * 1e3:.1f} mm ({worst[1]}) -> {out}", flush=True)


# --- plan (GPU) ---------------------------------------------------------------------------------------------
# (moved to roplay.sim.curobo_plan, shared with the planner service roplay.sim.curobo_service)
from roplay.sim.curobo_plan import Planner, own_voxels as _own_voxels, v2_robot_cfg  # noqa: E402,F401
from roplay.sim.curobo_plan import drop_item as _drop_item, shrink_item as _shrink_item  # noqa: E402,F401
from roplay.sim.curobo_plan import metrics_cfg as _metrics, patch_curobo as _patch_curobo  # noqa: E402,F401


def unseen_voxel(d: Path, world_gap: float, margin: float = 0.008, up: int = 2) -> dict:
    """Unseen space (the look's keepout grid, keepout.npz) as one cuRobo ESDF voxel grid instead of ~2,300
    merged cuboids (those cost ~1 s per plan: every robot sphere against every box). The ESDF and its
    shift: roplay.sim.curobo_plan.unseen_esdf_np (a robot sphere keeps `margin` from unseen space instead
    of world_gap). Outside the grid cuRobo reads "free", as the gate does."""
    import mujoco
    import numpy as np

    from roplay.sim.curobo_plan import unseen_esdf_np, unseen_voxel_world

    z = np.load(d / "keepout.npz")
    U, lo, res, Tfb = z["unseen"].astype(bool), np.asarray(z["lo"], float), float(z["res"]), z["T_floor_to_base"]
    sdf = unseen_esdf_np(U, res, world_gap, margin=margin, up=up)
    r = res / up
    centre = lo + np.array(sdf.shape) * r / 2
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Tfb[:3, :3]).ravel())
    c = Tfb[:3, :3] @ centre + Tfb[:3, 3]
    out = unseen_voxel_world(sdf, r, [*c, *q])
    out["_note"] = {"shape": list(U.shape), "cells_unseen": int(U.sum()), "margin_m": margin, "shift_m": world_gap - margin}
    return out


def cmd_plan(a) -> None:
    import numpy as np
    import yaml

    for d in sorted(Path(a.out).iterdir()):
        if not (d / "legs.json").exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        legs = json.loads((d / "legs.json").read_text())["legs"]
        world0 = yaml.safe_load((d / "world.yml").read_text())
        for kind in ("mesh",):
            for v in (world0.get(kind) or {}).values():
                v["file_path"] = str((d / v["file_path"]).resolve())
        planners, out = {}, []
        item = json.loads((d / "legs.json").read_text())["summary"]["item"]
        if a.dry_run:  # no cuRobo: the skills' own paths as the "plans" (checks export -> verify end to end)
            for leg in legs:
                sp = leg["skills_path"]
                out.append({"k": leg["k"], "stage": leg["stage"], "ok": True, "plan_ms": [0.0], "dt": None,
                            "t": sp["t"], "joint_names": sp["joint_names"], "q": sp["q"],
                            "skills_duration_s": leg["duration_s"]})
            (d / _pf(a)).write_text(json.dumps({"api": "dry-run (the skills' own paths)", "plans": out}))
            print(f"{d.name}: {len(out)} dry-run plans")
            continue
        vox = None
        if a.unseen == "voxel" and (d / "keepout.npz").exists():
            world0["cuboid"] = {n: v for n, v in (world0.get("cuboid") or {}).items() if not n.startswith("unseen_")}
            vox = unseen_voxel(d, a.act_dist, margin=a.unseen_margin)
            print(f"{d.name}: unseen space as an ESDF voxel grid {vox['_note']}", flush=True)
            vox.pop("_note")
        carried = False
        for leg in legs:
            names = leg["skills_path"]["joint_names"]
            start, goal = [leg["start"][j] for j in names], [leg["goal"][j] for j in names]
            dq = max(abs(g - s) for g, s in zip(goal, start))
            if a.hold_below is not None and dq <= a.hold_below:
                # (start == goal, e.g. "home" right after a retreat that ended at home: nothing to plan; the
                # hold is the plan -- our gate still checks it -- and it is left out of the plan times)
                out.append({"k": leg["k"], "stage": leg["stage"], "ok": True, "plan_ms": [], "ok_each": [True],
                            "attempts": [], "dt": a.dt, "source": "hold", "warm_s": 0.0, "world_ms": None,
                            "joint_names": names, "q": [start, goal], "skills_duration_s": leg["duration_s"]})
                print(f"  leg {leg['k']} {leg['stage']}: hold (max |goal - start| {dq:.2g} rad), no plan", flush=True)
                continue
            world = json.loads(json.dumps(world0))
            if vox is not None:
                world["voxel"] = {"unseen": vox}
            carried |= bool(leg["held"])
            if carried or leg["stage"] in ("pick:reach",):
                # once carried: out (held: our gate checks it carried rigidly; after: world.yml's copy is stale,
                # the look before the pick). The reach: shrunk by the world gap (_shrink_item: >= 0 mm from it)
                gone = _drop_item(world, item) if carried else _shrink_item(world, item, a.act_dist)
                if not gone:
                    raise ValueError(f"{d.name}: item {item} not found in world.yml")
            if a.locked_as_world:  # the links that don't move as exact world meshes, not fitted spheres
                wl = yaml.safe_load((d / leg["world_locked"]).read_text()) or {}
                for kind, objs in wl.items():
                    for v in objs.values():
                        if "file_path" in v:
                            v["file_path"] = str((d / v["file_path"]).resolve())
                    world.setdefault(kind, {}).update(objs)
            # one warm planner per robot config (gripper width; its locked joints): later legs on the same
            # robot swap the world in (update_world), as a planner service warmed at boot would
            held = leg["held"] if a.held else None
            key = leg["robot_cfg"] + (f"+{held['item']}" if held else "")
            world_ms = None
            if key in planners:
                world_ms = round(planners[key].update_world(world), 1)
            else:
                t0 = time.perf_counter()
                rc = yaml.safe_load((d / leg["robot_cfg"]).read_text())
                if a.fit:  # the grippers' spheres refitted (fewer / more), buffers = their new under-coverage
                    from roplay.sim.curobo_export import refit_spheres

                    p_mm, n_max = a.fit.split(":")
                    sp, buf = refit_spheres(d, float(p_mm) / 1e3, int(n_max))
                    kin = rc["robot_cfg"]["kinematics"]
                    kin["collision_spheres"].update(sp)
                    kin["collision_sphere_buffer"].update({k: round(float(v), 5) for k, v in buf.items()})
                if a.tip_fit:  # the fingertip links (gripper_*_link4) alone, fitted finer: N spheres, grid step mm
                    from roplay.sim.curobo_export import refit_spheres

                    n_tip, step_mm = a.tip_fit.split(":")
                    sp, buf = refit_spheres(d, 0.0, int(n_tip), suffixes=("_link4",), ks=(int(n_tip),),
                                            step=float(step_mm) / 1e3)
                    kin = rc["robot_cfg"]["kinematics"]
                    kin["collision_spheres"].update(sp)
                    kin["collision_sphere_buffer"].update({k: round(float(v), 5) for k, v in buf.items()})
                    print(f"  tip fit {a.tip_fit}: " + ", ".join(f"{k} {len(v)} spheres buf {buf[k] * 1e3:.1f} mm"
                                                                for k, v in sp.items()), flush=True)
                if a.locked_as_world:
                    kin = rc["robot_cfg"]["kinematics"]
                    mv = tuple(leg["moving_links"])
                    # (the shoulder, arm links 1-2, sits on the torso: the gate checks it against the world only
                    # (gate._SHOULDER); cuRobo can't exempt it from the locked links alone, so it is left to the gate)
                    keep = lambda n: n.startswith(mv) and not n.startswith(SHOULDER)  # noqa: E731
                    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if keep(n)]
                    kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if keep(n)}
                if held:  # the held item carried with its hand link, covered and shrunk by the gap
                    from roplay.sim.curobo_export import held_item_spheres

                    kin = rc["robot_cfg"]["kinematics"]
                    hs = held_item_spheres(held, a.act_dist)
                    kin["collision_spheres"][held["link"]] = list(kin["collision_spheres"].get(held["link"], [])) + hs
                    if held["link"] not in kin["collision_link_names"]:
                        kin["collision_link_names"].append(held["link"])
                    print(f"  held {held['item']}: {len(hs)} spheres on {held['link']}", flush=True)
                kw = {"num_trajopt_seeds": a.trajopt_seeds} if a.trajopt_seeds else {}
                planners[key] = Planner(rc, world, a.dt, a.act_dist, a.opt_act, Path(a.out) / "_urdf", graph=a.graph,
                                        max_attempts=a.attempts, graph_attempt=a.graph_attempt,
                                        finetune=a.finetune, **kw)
                planners[key].warm_s = round(time.perf_counter() - t0, 1)
                print(f"{d.name}: planner {key} warm in {planners[key].warm_s:.1f} s ({planners[key].api}) "
                      f"trajopt {planners[key].trajopt_budget}", flush=True)
            p = planners[key]
            assert names == p.joint_names, (names, p.joint_names)
            times, oks, q, info, atts, gas, splits = [], [], [], {}, [], [], []
            for _ in range(a.repeats):
                ok, qq, ms, inf = p.plan(start, goal)
                times.append(ms)
                oks.append(ok)
                atts.append(inf.get("attempts"))
                gas.append(inf.get("graph_attempt"))
                splits.append(inf.get("split"))
                if ok or not q:
                    q, info = qq, inf
            ok = any(oks)  # (a success's trajectory is kept; ok_each: how many of the repeats succeeded)
            out.append({"k": leg["k"], "stage": leg["stage"], "ok": ok, "plan_ms": times, "ok_each": oks, "attempts": atts,
                        "graph_attempt_each": gas, "split_each": splits if any(splits) else None,
                        "dt": info.get("dt", a.dt), "source": info.get("source"),
                        "warm_s": p.warm_s if world_ms is None else 0.0, "world_ms": world_ms,
                        "joint_names": names, "q": q, "skills_duration_s": leg["duration_s"]})
            print(f"  leg {leg['k']} {leg['stage']}: {'ok' if ok else 'FAILED'} ({sum(oks)}/{len(oks)}) first {times[0]:.1f} ms, "
                  f"warm median {np.median(times[1:] or times):.1f} ms p95 {np.percentile(times[1:] or times, 95):.1f} ms, "
                  f"{len(q)} samples ({info.get('source')})"
                  + (f" last split {splits[-1]} attempts {atts[-1]}" if splits[-1] else ""), flush=True)
        (d / _pf(a)).write_text(json.dumps({"api": next(iter(planners.values())).api if planners else None,
                                                  "act_dist": a.act_dist, "opt_act": a.opt_act, "graph": a.graph,
                                                  "fit": a.fit, "tip_fit": a.tip_fit, "trajopt_seeds": a.trajopt_seeds, "unseen": a.unseen,
                                                  "attempts": a.attempts, "graph_attempt": a.graph_attempt,
                                                  "finetune": a.finetune,
                                                  "hold_below": a.hold_below, "held": a.held,
                                                  "plans": out}))
        del planners
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


# --- verify (CPU) -------------------------------------------------------------------------------------------
def cmd_verify(a) -> None:
    import numpy as np

    from roplay.embodiment.profile import load_profile
    from roplay.robot.safety import position_violations
    from roplay.sim.gate_traj import TrajectoryGate
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    P = load_profile("agibot_g2_omnipicker")
    cap = P.control.max_joint_vel_rad_s
    rows, today_ok, curobo_ok, n_legs, times = [], 0, 0, 0, []
    looks = {}
    for d in sorted(Path(a.out).iterdir()):
        if not (d / _pf(a)).exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        L = json.loads((d / "legs.json").read_text())
        plans = {p["k"]: p for p in json.loads((d / _pf(a)).read_text())["plans"]}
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
            SQ = np.array(leg["skills_path"]["q"])
            row = {"look": d.name, "k": leg["k"], "stage": leg["stage"], "today_gate_ok": leg["skills_gate"]["ok"],
                   "curobo_ok": bool(p and p["ok"]), "skills_duration_s": leg["duration_s"],
                   "skills_path_rad": round(float(np.abs(np.diff(SQ, axis=0)).sum()), 3) if len(SQ) > 1 else 0.0,
                   "skills_servo_refuses": sorted({v.split("=")[0] for q in SQ for v in position_violations(
                       P, dict(zip(leg["skills_path"]["joint_names"], map(float, q))))}) or None}
            if p and p.get("source") == "hold":
                row.update(hold=True, ok_each="hold")
            elif p:
                pm = p["plan_ms"]
                row.update(plan_first_ms=round(pm[0], 1), plan_p50_ms=round(float(np.median(pm[1:] or pm)), 1),
                           plan_p95_ms=round(float(np.percentile(pm[1:] or pm, 95)), 1), warm_s=p.get("warm_s"),
                           ok_each=f"{sum(p.get('ok_each', [p['ok']]))}/{len(p.get('ok_each', [p['ok']]))}",
                           attempts=sorted({x for x in p.get("attempts") or [] if x is not None}) or None,
                           world_ms=p.get("world_ms"))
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
                # what the servo would refuse (roplay.robot.safety: safe ranges, the wrist |a|+|b| rule), per sample
                sv = sorted({v.split("=")[0] for q in p["q"] for v in position_violations(P, dict(zip(names, q)))})
                row.update(servo_refuses=sv or None)
                row.update(gate_ok=chk["ok"], violations=chk["violations"][:3], vmax_rad_s=round(vmax, 3),
                           over_cap=vmax > cap + 1e-3, duration_s=round(float(T[-1] - T[0]), 2),
                           path_rad=round(float(np.abs(np.diff(Q, axis=0)).sum()), 3) if len(Q) > 1 else 0.0,
                           min_world_m=_mins(chk["min_world_m"]), min_self_m=_mins(chk["min_self_m"]),
                           min_unseen_m=_mins(chk["min_unseen_m"]))
            look_ok &= bool(row.get("gate_ok"))
            rows.append(row)
        looks[d.name] = {"today_rehearsal_ok": s["rehearsal_ok"], "curobo_all_legs_pass_gate": look_ok}
    passed = [r for r in rows if r.get("gate_ok")]
    p95 = float(np.percentile(times, 95)) if times else None
    spec = {
        "success": {"today_legs_pass_gate": today_ok, "curobo_legs_planned": curobo_ok,
                    "curobo_legs_pass_gate": len(passed), "legs": n_legs,
                    "holds_not_planned": sum(bool(r.get("hold")) for r in rows),
                    "PASS": len(passed) >= today_ok and all(v["curobo_all_legs_pass_gate"] for v in looks.values()
                                                            if v["today_rehearsal_ok"])},
        "gate_pass_rate": {"value": round(len(passed) / curobo_ok, 3) if curobo_ok else None,
                           "min": SPEC["gate_pass_rate_min"],
                           "PASS": bool(curobo_ok) and len(passed) / curobo_ok >= SPEC["gate_pass_rate_min"]},
        "p95_plan_ms": {"value": round(p95, 1) if p95 is not None else None, "p50": round(float(np.median(times)), 1) if times else None,
                        "max": SPEC["p95_plan_ms_max"], "PASS": p95 is not None and p95 < SPEC["p95_plan_ms_max"]},
        "speed_cap": {"over_cap_legs": sum(bool(r.get("over_cap")) for r in rows), "cap_rad_s": cap,
                      "note": "info: the real run re-times to the cap anyway (timing.py / TOPP-RA)"},
        "servo_rules": {"legs_the_servo_would_refuse": sum(bool(r.get("servo_refuses")) for r in rows),
                        "todays_legs_the_servo_would_refuse": sum(bool(r.get("skills_servo_refuses")) for r in rows),
                        "note": "info: roplay.robot.safety.position_violations on every plan sample (safe ranges, "
                                "sum_abs_max wrist rule); our gate checks clearance only"},
        "looks": looks}
    spec["PASS"] = all(spec[k]["PASS"] for k in ("success", "gate_pass_rate", "p95_plan_ms"))
    spec["planned_with"] = {d.name: {k: v for k, v in json.loads((d / _pf(a)).read_text()).items() if k != "plans"}
                            for d in sorted(Path(a.out).iterdir()) if (d / _pf(a)).exists()}
    Path(a.out, _pf(a, "spec")).write_text(json.dumps({"spec": spec, "legs": rows}, indent=1, default=str))
    print(json.dumps(spec, indent=1, default=str))


def cmd_table(a) -> None:
    """Markdown table of spec_<tag>.json (one row per leg) for the results doc."""
    z = json.loads(Path(a.out, _pf(a, "spec")).read_text())

    def f(v, nd=1):
        return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    if a.by_look:  # one row per look: legs, gate verdicts, plan times, path / duration vs today's
        import numpy as np

        print("| look | today | legs (today pass) | cuRobo planned | pass our gate | worst p50 ms | worst p95 ms "
              "| path / today's | duration / today's | failures |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        looks = {}
        for r in z["legs"]:
            looks.setdefault(r["look"], []).append(r)
        for name, v in z["spec"]["looks"].items():
            R = looks.get(name, [])
            okr = [r for r in R if r.get("gate_ok")]
            pr = sum(r["path_rad"] for r in okr) / max(1e-9, sum(r["skills_path_rad"] for r in okr)) if okr else None
            dr = sum(r["duration_s"] for r in okr) / max(1e-9, sum(r["skills_duration_s"] for r in okr)) if okr else None
            p50 = max((r["plan_p50_ms"] for r in R if r.get("plan_p50_ms") is not None), default=None)
            p95 = max((r["plan_p95_ms"] for r in R if r.get("plan_p95_ms") is not None), default=None)
            bad = [f"{r['k']} {r['stage']}: " + ("not planned" if not r["curobo_ok"] else "gate " + "; ".join(map(str, r["violations"]))[:60])
                   for r in R if not r.get("gate_ok")]
            print(f"| {name} | {'pass' if v['today_rehearsal_ok'] else 'FAIL'} | {len(R)} ({sum(bool(r['today_gate_ok']) for r in R)}) "
                  f"| {sum(bool(r['curobo_ok']) for r in R)} | {len(okr)} | {f(p50)} | {f(p95)} | {f(pr, 2)} | {f(dr, 2)} "
                  f"| {'; '.join(bad) or '-'} |")
        T = [r for r in z["legs"] if r.get("gate_ok")]
        if T:
            print(f"\nall legs passing our gate: path {sum(r['path_rad'] for r in T) / sum(r['skills_path_rad'] for r in T):.3f} "
                  f"x today's, duration {sum(r['duration_s'] for r in T) / sum(r['skills_duration_s'] for r in T):.3f} x today's; "
                  f"per-leg p95 > 100 ms: {sum((r.get('plan_p95_ms') or 0) > 100 for r in z['legs'])} of "
                  f"{sum(r.get('plan_p95_ms') is not None for r in z['legs'])} planned legs")
        s = z["spec"]
        print(f"\nsuccess {s['success']}\ngate pass rate {s['gate_pass_rate']}\nplan time {s['p95_plan_ms']}\nPASS {s['PASS']}"
              f"\nservo rules {s.get('servo_rules')}")
        return
    print("| look | leg | today gate | cuRobo ok | first ms | p50 ms | p95 ms | our gate | path rad (today) "
          "| duration s (today) | min world mm |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in z["legs"]:
        mw = r.get("min_world_m")
        print(f"| {r['look']} | {r['k']} {r['stage']} | {'pass' if r['today_gate_ok'] else 'FAIL'} "
              f"| {r.get('ok_each') or ('yes' if r['curobo_ok'] else 'no')} | {f(r.get('plan_first_ms'), 0)} "
              f"| {f(r.get('plan_p50_ms'))} | {f(r.get('plan_p95_ms'))} "
              f"| {'-' if 'gate_ok' not in r else ('pass' if r['gate_ok'] else 'FAIL: ' + '; '.join(map(str, r['violations']))[:80])} "
              f"| {f(r.get('path_rad'), 2)} ({f(r['skills_path_rad'], 2)}) "
              f"| {f(r.get('duration_s'), 2)} ({f(r['skills_duration_s'], 2)}) "
              f"| {f(mw[0] * 1e3 if mw and mw[0] is not None else None)} |")
    s = z["spec"]
    print(f"\nsuccess {s['success']}\ngate pass rate {s['gate_pass_rate']}\nplan time {s['p95_plan_ms']}\nPASS {s['PASS']}"
          f"\nservo rules {s.get('servo_rules')}")
    bad = [f"{r['look']} {r['k']}: {r.get('servo_refuses')}" for r in z["legs"] if r.get("servo_refuses")]
    if bad:
        print("servo would refuse:", "; ".join(bad))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("export", "relock", "plan", "verify", "table"))
    ap.add_argument("--erode", type=float, default=None,
                    help="relock: m the locked links' hulls shrink by (default REHEARSE_GAP - SELF_GAP; 0 = as the twin)")
    ap.add_argument("--out", default=str(ROOT / "out" / "curobo"))
    ap.add_argument("--looks", nargs="*")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.01, help="s between plan samples (the servo's 100 Hz)")
    ap.add_argument("--act-dist", type=float, default=0.02,
                    help="m: the world gap a cuRobo plan must keep to succeed (its metrics rollout; = REHEARSE_GAP)")
    ap.add_argument("--opt-act", type=float, default=0.03, help="m: cuRobo's optimiser collision activation distance")
    ap.add_argument("--graph", default="prm", choices=("prm", "rrt"), help="cuRobo's graph planner (seeds)")
    ap.add_argument("--unseen", default="voxel", choices=("voxel", "cuboids"),
                    help="unseen space as one ESDF voxel grid (default) or as the merged cuboids in world.yml")
    ap.add_argument("--unseen-margin", type=float, default=0.008, help="m cuRobo keeps from unseen space (voxel)")
    ap.add_argument("--looks-file", default=None, help="export: looks.json of scripts/curobo_random_looks.py")
    ap.add_argument("--skip-done", action="store_true", help="export: skip looks already exported")
    ap.add_argument("--tag", default=None, help="plan / verify: plans_<tag>.json, spec_<tag>.json")
    ap.add_argument("--fit", default=None, help="plan: refit the grippers' spheres, 'PROTRUDE_MM:MAX_PER_LINK' (e.g. 20:16)")
    ap.add_argument("--tip-fit", default=None,
                    help="plan: then refit the fingertip links (gripper_*_link4) finer, 'N_SPHERES:STEP_MM' (e.g. 256:1.5)")
    ap.add_argument("--trajopt-seeds", type=int, default=None, help="plan: cuRobo's num_trajopt_seeds (default: its 4)")
    ap.add_argument("--attempts", type=int, default=4, help="plan: plan_cspace max_attempts")
    ap.add_argument("--graph-attempt", type=int, default=1,
                    help="plan: plan_cspace enable_graph_attempt (0: graph seeds from the first attempt; 1: linear "
                         "first; -1: auto per plan, graph first if the straight joint-space line leaves the gap; "
                         "-2: mixed, one attempt with a linear seed and graph seeds together, then graph attempts)")
    ap.add_argument("--finetune", type=int, default=1,
                    help="plan: TrajOpt finetune_attempts (extra 25-iteration refinement passes; v0.9 default 1)")
    ap.add_argument("--by-look", action="store_true", help="table: one row per look instead of per leg")
    ap.add_argument("--held", action="store_true",
                    help="plan: the held item in cuRobo's model, as spheres on the hand link covering it, shrunk by "
                         "the gap (curobo_export.held_item_spheres); default: left out (our gate checks it)")
    ap.add_argument("--hold-below", type=float, default=None,
                    help="plan: rad; a leg whose goal is this close to its start (every joint) is a hold, not planned "
                         "(left out of the plan times; our gate still checks it). Default: every leg planned")
    ap.add_argument("--dry-run", action="store_true", help="plan: no cuRobo, the skills' own paths as the plans")
    ap.add_argument("--spheres-for-locked", dest="locked_as_world", action="store_false",
                    help="check the torso / head / other arm by their fitted spheres (self-collision) instead of "
                         "as exact world meshes (default: world meshes, the planned arm's spheres only)")
    a = ap.parse_args()
    {"export": cmd_export, "relock": cmd_relock, "plan": cmd_plan, "verify": cmd_verify, "table": cmd_table}[a.step](a)


if __name__ == "__main__":
    main()
