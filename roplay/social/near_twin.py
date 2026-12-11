"""The near gate in the twin, with the twin's own head colour + depth (registered, as the robot's driver delivers it;
sensor noise on: range-squared depth noise, holes, edge dropouts, colour noise and exposure flicker: roplay.sim.sensors):

    walker@X  a person walking back and forth behind the counter X m from the robot, nobody near -> no glance expected
    near      the greeting demo's person: walks up to the counter, waves, later bows -> glances on arrival, wave, bow
    both      the two at once (walker at 3.5 m) -> glances on the near person only
    arm       nobody; the robot's own right arm swings through the view, with blind_when_arms_move OFF so that only the
              own-body mask stands between the arm and a glance: mask on vs off

No model: the gate's decisions only (a glance = the scheduler's go; it takes the ESTIMATED Thor time of a "nothing"
sight turn, then the next is free after the gap). Each scene is rendered once; every configuration (R, threshold,
signal, mask) is replayed on the same frames.

    python -m roplay.social.near_twin --out results/social/glance_near_twin_1210.json [--frames DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.social.glance import load_config, load_policy, pick_strip
from roplay.social.near_gate import NearConfig, NearScheduler, NearView, OwnBodyMask, distance_m, make_view

GLANCE_S = 0.8  # a "nothing" sight turn of 3 frames, Thor ESTIMATE (greeting_glance.thor_sight_s; the 12-10 demo: 0.8 s)
WALKER_XS = (3.0, 3.5, 4.0)  # m from base_link: the walker's line behind the counter
BOTH_WALKER_X = 3.5
WALK_HALF_Y = 1.7  # m: the walk runs between -1.7 and +1.7 across the view (the clip travels 3.4 m)
WALK_PAUSE_S = 1.0  # standing at each end before walking back
SCENE_S = 30.0  # twin seconds per scene (the near person's walk, wave and bow fit: ~24 s)
BOW_AFTER_WAVE_S = 6.0  # the near person bows this long after the wave ends
ARM = "right"
ARM_SWING_RAD = 0.5  # the arm test swings the shoulder joints this far either side of the start pose ...
ARM_PERIOD_S = 4.0  # ... with this period
# CMU 2_01 "walk" (subject 2): a plain walk, 3.4 m in 2.9 s, the body within 0.3 m of its line (twin_person's
# "walk", CMU 138_11, is a "Story": its arms reach 0.7 m toward the robot). CMU: free for all uses
WALKER_CLIP = ("2", "2_01", 120.0)
WALKER_PREFIX = "person_walker_"  # starts with sight.PERSON_PREFIX: counts as a person in the scene


def walker_choreography(x: float, duration_s: float):
    """Back and forth along y at x (facing along the walk), pausing at each end, until duration_s."""
    from roplay.social.twin_person import Choreography, ClipRef, load_clip, place

    frames, fps = load_clip(ClipRef(*WALKER_CLIP))
    ch = Choreography(absent_before=False)
    t, k = 0.0, 0
    while t < duration_s:
        y, yaw = (WALK_HALF_Y, np.pi / 2) if k % 2 == 0 else (-WALK_HALF_Y, -np.pi / 2)
        seg = ch.add(f"walk{k}", t, place(frames, (x, y), yaw, walk=True), fps)
        t = seg.t1 + WALK_PAUSE_S
        k += 1
    return ch


def near_choreography():
    """The greeting demo's person (roplay.social.greeting / greeting_glance): walks up to SPOT, waves, then bows."""
    from roplay.social.greeting import BOW, SPOT, WALK
    from roplay.social.greeting_glance import WAVE, WAVE_AFTER_S
    from roplay.social.twin_person import ClipRef, Choreography, load_clip, place

    ch = Choreography(absent_before=False)
    walk, fw = load_clip(ClipRef(*WALK))
    ch.add("walk", 0.0, place(walk, SPOT, np.pi, walk=True), fw)
    wave, fv = load_clip(ClipRef(*WAVE))
    ch.add("wave", ch.segments[0].t1 + WAVE_AFTER_S, place(wave, SPOT, np.pi), fv)
    bow, fb = load_clip(ClipRef(*BOW))
    ch.add("bow", ch.segments[1].t1 + BOW_AFTER_WAVE_S, place(bow, SPOT, np.pi), fb)
    return ch


def build_robot(people: Sequence, noise: bool, seed: int = 0):
    """The demo table twin (roplay.orchestrator.table_bench SCENE) with the people, the head at the demo's social gaze."""
    from roplay.orchestrator.table_bench import SCENE
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene
    from roplay.social.greeting import GAZE_PITCH

    r = SimRobot(seed=seed, scene=to_scene(load(SCENE), seed), sensor_noise=noise,
                 start_joints=_snapshot_joints(SNAPSHOT), scene_extras=[p.add_to for p in people])
    a = r._act["idx13_head_joint3"]
    r.d.ctrl[a] = GAZE_PITCH
    r._target["idx13_head_joint3"] = GAZE_PITCH
    r.wait(1.0)
    return r


@dataclass
class Scene:
    name: str
    views: List[NearView]  # with the own-body mask
    plain: List[NearView]  # without it
    zviews: List[NearView]  # with it, R compared with the depth image's z (near.distance: z), not the range
    doing: List[Dict[str, str]]  # per frame: what each person is doing
    geometry: Dict = field(default_factory=dict)
    mask_ms: List[float] = field(default_factory=list)
    arms_moving: List[bool] = field(default_factory=list)


def _cam_pos(r, name: str = "head_color") -> np.ndarray:
    import mujoco

    return r.d.cam_xpos[mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_CAMERA, name)].copy()


def render(name: str, noise: bool, cfg: NearConfig, own: OwnBodyMask, walker_x: Optional[float] = None,
           near: bool = False, arm: bool = False, duration_s: float = SCENE_S, frames_dir: Optional[Path] = None,
           rate_hz: float = 10.0) -> Scene:
    import mujoco

    from roplay.rally.human import J
    from roplay.social.twin_person import TwinPerson

    people, who = [], []
    if walker_x is not None:
        people.append(TwinPerson(walker_choreography(walker_x, duration_s), prefix=WALKER_PREFIX))
        who.append("walker")
    if near:
        people.append(TwinPerson(near_choreography()))
        who.append("near")
    r = build_robot(people, noise)
    arm_q = {}
    if arm:
        arm_q = {n: r._q(n) for n in r.profile.joints if f"_arm_{ARM[0]}_" in n and n.endswith(("joint1", "joint2"))}
    cam = _cam_pos(r)
    cam_R = r.d.cam_xmat[mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_color")].reshape(3, 3).copy()
    geo = {"head_camera_world_m": [round(float(x), 3) for x in cam], "noise": noise}
    sc = Scene(name, [], [], [], [], geo)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
    for k in range(int(duration_s * rate_hz)):
        t = round(k / rate_hz, 2)
        joints_seen = []
        for p in people:
            joints_seen.append(p.pose(r.m, r.d, t))
        moving = False
        if arm_q:
            s = ARM_SWING_RAD * np.sin(2 * np.pi * t / ARM_PERIOD_S)
            for n, q0 in arm_q.items():
                r.d.qpos[r.m.jnt_qposadr[r.m.joint(n).id]] = q0 + s
            moving = True
        mujoco.mj_forward(r.m, r.d)
        r._frames.clear()
        c, d = r.camera_frame("head_color"), r.camera_frame("head_depth")
        raw = np.asarray(d.image)
        z_img = raw.astype(np.float32) * float(d.depth_scale_m)
        z = distance_m(z_img, cfg)
        t0 = time.perf_counter()
        mask = own(raw, d.joints)
        sc.mask_ms.append((time.perf_counter() - t0) * 1000.0)
        sc.views.append(make_view(t, c.image, z, cfg.grid_px, mask))
        sc.plain.append(make_view(t, c.image, z, cfg.grid_px))
        sc.zviews.append(make_view(t, c.image, z_img, cfg.grid_px, mask))
        sc.arms_moving.append(moving)
        sc.doing.append({w: (p.choreo.doing(t) or "standing") for w, p in zip(who, people)})
        for w, jn in zip(who, joints_seen):  # the person's distances from the head camera (the R evidence)
            if jn is None:
                continue
            hip = 0.5 * (jn[J["l_hip"]] + jn[J["r_hip"]])
            near_pt = np.nanmin(np.linalg.norm(jn - cam, axis=1))
            g = geo.setdefault(f"{w}_distance_m", {"hip_min": 9e9, "hip_max": 0.0, "nearest_point_min": 9e9})
            dh = float(np.linalg.norm(hip - cam))
            g["hip_min"], g["hip_max"] = round(min(g["hip_min"], dh), 3), round(max(g["hip_max"], dh), 3)
            g["nearest_point_min"] = round(min(g["nearest_point_min"], float(near_pt)), 3)
            zc = -(jn[np.all(np.isfinite(jn), axis=1)] - cam) @ cam_R[:, 2]  # along the optical axis (MuJoCo: -z)
            g["z_min"] = round(min(g.get("z_min", 9e9), float(zc.min())), 3)  # what the depth image reads
            if w == "near" and sc.doing[-1]["near"] in ("wave", "bow", "standing") and t > 8.0:
                g["standing_hip_m"] = round(dh, 3)
        if frames_dir is not None and k % int(rate_hz) == 0:
            import cv2

            cv2.imwrite(str(frames_dir / f"{name}_{k:04d}.jpg"), cv2.cvtColor(c.image, cv2.COLOR_RGB2BGR))
    return sc


def replay(sc: Scene, cfg: NearConfig, mask: bool = True, blind: Optional[bool] = None, z: bool = False) -> List[Dict]:
    """The gate on a rendered scene: the go slots (time, what the people were doing, the near-change share)."""
    pol = load_policy()
    if blind is not None:
        pol = replace(pol, blind_when_arms_move=blind)
    sched = NearScheduler(pol, cfg)
    span = float(load_config()["strip"]["span_s"])
    k = int(load_config()["strip"]["frames"])
    views = sc.zviews if z else (sc.views if mask else sc.plain)
    tv = [(v.t, v) for v in views]
    out, busy_until, ref = [], -1.0, None
    for i, (t, v) in enumerate(tv):
        if ref is not None and t + 1e-9 >= busy_until:
            sched.done(ref)
            ref = None
        slot = sched.step(t, lambda: [x for _, x in pick_strip(tv[:i + 1], t, k, span)], arms_moving=sc.arms_moving[i])
        if slot is not None and slot.go:
            out.append({"t": t, "doing": sc.doing[i], "change": round(slot.change or 0.0, 4),
                        "near": round(slot.near or 0.0, 4)})
            busy_until, ref = t + GLANCE_S, v
    return out


def configs(base: NearConfig) -> Dict[str, NearConfig]:
    out = {f"R={r:g}": NearConfig.from_policy(load_policy().near, radius_m=r) for r in (1.5, 2.0, 2.5, 3.0)}
    out.update({f"R={base.radius_m:g} share x{s:g}": replace(base, min_share=base.min_share * s) for s in (0.5, 2.0)})
    out.update({f"R={base.radius_m:g} signal={g}": replace(base, signal=g) for g in ("color", "either")})
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--frames", type=Path, default=None, help="save one head frame per second here (not the repo)")
    ap.add_argument("--no-noise", action="store_true")
    a = ap.parse_args(argv)
    base = NearConfig.from_policy(load_policy().near)
    own = OwnBodyMask(base.radius_m + 1.0)  # the sweep goes to 3 m: mask out to the farthest R swept + a margin
    noise = not a.no_noise
    scenes = [render(f"walker@{x:g}", noise, base, own, walker_x=x, frames_dir=a.frames) for x in WALKER_XS]
    scenes.append(render("near", noise, base, own, near=True, frames_dir=a.frames))
    scenes.append(render("both", noise, base, own, walker_x=BOTH_WALKER_X, near=True, frames_dir=a.frames))
    scenes.append(render("arm", noise, base, own, arm=True, duration_s=2 * ARM_PERIOD_S * 2, frames_dir=a.frames))
    out = {"noise": noise, "glance_s": GLANCE_S, "policy": load_policy().near, "scenes": {}}
    for sc in scenes:
        res: Dict = {"geometry": sc.geometry, "frames": len(sc.views),
                     "own_mask_ms": {"median": round(float(np.median(sc.mask_ms)), 2),
                                     "p90": round(float(np.percentile(sc.mask_ms, 90)), 2)},
                     "near_share_median": round(float(np.median([float(((v.z > 0) & (v.z < base.radius_m)).mean())
                                                                 for v in sc.views])), 4), "configs": {}}
        if sc.name == "arm":
            for m in (True, False):
                g = replay(sc, base, mask=m, blind=False)
                res["configs"][f"default, own-body mask {'on' if m else 'off'}, blind off"] = {"glances": len(g), "at": g}
            g = replay(sc, base, mask=False, blind=True)
            res["configs"]["default, mask off, blind on (the policy)"] = {"glances": len(g), "at": g}
        else:
            for name, cfg in [*configs(base).items(), (f"R={base.radius_m:g} distance=z", base)]:
                g = replay(sc, cfg, z=name.endswith("distance=z"))
                res["configs"][name] = {"glances": len(g), "at": g,
                                        "by_near_person": sum(1 for x in g if x["doing"].get("near")),
                                        "while": sorted({x["doing"].get("near", "") for x in g} - {""})}
        out["scenes"][sc.name] = res
        print(sc.name, {k: v["glances"] for k, v in res["configs"].items()}, res["own_mask_ms"], flush=True)
    text = json.dumps(out, indent=1, default=str)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
