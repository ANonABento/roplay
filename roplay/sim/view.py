"""Look at the twin.

    mjpython -m roplay.sim.view              # interactive viewer (macOS needs mjpython)
    python -m roplay.sim.view --png out_dir  # render a few fixed views to PNGs (headless)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from roplay.embodiment.profile import load_profile
from roplay.sim.g2_model import FLOOR_CONAFF, FLOOR_CONTYPE, load_model

# Ready pose: arm joints that put the twin's flanges at the rest positions measured on the real
# robot (probe 2026-11-26: right ~(0.637, -0.248, 0.899), left ~(0.656, 0.235, 0.947) m in
# base_link), found by IK with the body/head at zero clamped into their safe ranges. The real rest joint angles weren't recorded.
READY = {
    "idx61_arm_r_joint1": -0.678,
    "idx62_arm_r_joint2": -1.478,
    "idx63_arm_r_joint3": -0.048,
    "idx64_arm_r_joint4": -0.154,
    "idx65_arm_r_joint5": -0.001,
    "idx66_arm_r_joint6": 0.033,
    "idx67_arm_r_joint7": -0.018,
    "idx21_arm_l_joint1": 0.545,
    "idx22_arm_l_joint2": -1.366,
    "idx23_arm_l_joint3": 0.318,
    "idx24_arm_l_joint4": -0.414,
    "idx25_arm_l_joint5": -0.026,
    "idx26_arm_l_joint6": 0.122,
    "idx27_arm_l_joint7": 0.055,
}

# Travel pose: arms folded down by the sides, grippers in front of the hips. Every arm and
# gripper part stays within 0.36 m of the base centre (inside the 0.40 m footprint the venue
# planner keeps clear). On the straight joint move from READY the arms stay 3 cm apart, no wider
# than 0.40 m to the side and no higher than 1.3 m. The hands do pass through table height, so
# back away from the table before tucking (SimRobot.go_to_station does). Found by searching in
# the twin (2026-11-27); not tried on the real robot yet.
TRAVEL = {
    "idx61_arm_r_joint1": -1.024,
    "idx62_arm_r_joint2": -1.721,
    "idx63_arm_r_joint3": -1.264,
    "idx64_arm_r_joint4": -0.434,
    "idx65_arm_r_joint5": 0.490,
    "idx66_arm_r_joint6": -0.032,
    "idx67_arm_r_joint7": 1.002,
    "idx21_arm_l_joint1": 1.207,
    "idx22_arm_l_joint2": -1.536,
    "idx23_arm_l_joint3": 0.604,
    "idx24_arm_l_joint4": -0.368,
    "idx25_arm_l_joint5": 0.753,
    "idx26_arm_l_joint6": -0.176,
    "idx27_arm_l_joint7": 0.562,
}


def add_stage(spec: mujoco.MjSpec) -> None:
    """Floor, lights, skybox -- the empty room. Scenes add the counter and items."""
    tex = spec.add_texture()
    tex.name, tex.type, tex.builtin = "grid", mujoco.mjtTexture.mjTEXTURE_2D, mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1, tex.rgb2, tex.width, tex.height = [0.82, 0.82, 0.8], [0.72, 0.72, 0.7], 512, 512
    mat = spec.add_material()
    mat.name = "grid"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [8, 8]
    floor = spec.worldbody.add_geom()
    floor.name, floor.type, floor.size, floor.material = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [10, 10, 0.1], "grid"
    floor.contype, floor.conaffinity = FLOOR_CONTYPE, FLOOR_CONAFF
    for pos in ([2, -2, 3], [-2, 2, 3]):
        light = spec.worldbody.add_light()
        light.pos, light.dir, light.diffuse = pos, -np.array(pos) / np.linalg.norm(pos), [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]


def ready_ctrl(m: mujoco.MjModel, profile, overrides=None) -> np.ndarray:
    q = {**READY, **(overrides or {})}
    ctrl = np.zeros(m.nu)
    for i in range(m.nu):
        name = m.actuator(i).name
        if name in profile.joints:
            lo, hi = profile.safe_range(name)
            ctrl[i] = min(max(q.get(name, 0.0), lo), hi)
    return ctrl


def settle(m, d, ctrl, secs=1.5):
    for i in range(m.nu):
        jid = m.actuator_trnid[i, 0]
        d.qpos[m.jnt_qposadr[jid]] = ctrl[i]
    d.ctrl[:] = ctrl
    for _ in range(int(secs / m.opt.timestep)):
        mujoco.mj_step(m, d)


def render_views(m, d, out: Path, size=(640, 480)) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    from roplay.sim import gl

    r = gl.renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    paths = []
    for name, az, el, dist, look in (("front", 180, -15, 2.6, [0, 0, 1.0]),
                                     ("side", 90, -15, 2.6, [0, 0, 1.0]),
                                     ("three_quarter", 140, -25, 2.2, [0.2, 0, 1.0]),
                                     ("gripper", 160, -30, 0.6, None)):
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = look if look is not None else d.site("right_tool_tcp").xpos
        r.update_scene(d, cam)
        p = out / f"{name}.png"
        _save_png(p, r.render())
        paths.append(p)
    for cname in ("head_color",):
        r2 = gl.renderer(m, *reversed(load_profile("agibot_g2_omnipicker").cameras[cname].size))
        r2.update_scene(d, camera=cname)
        p = out / f"cam_{cname}.png"
        _save_png(p, r2.render())
        paths.append(p)
    return paths


def _save_png(path: Path, rgb: np.ndarray) -> None:
    import zlib, struct
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path, default=None)
    args = ap.parse_args()
    profile = load_profile("agibot_g2_omnipicker")
    spec = load_model()
    add_stage(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    settle(m, d, ready_ctrl(m, profile))
    if args.png:
        for p in render_views(m, d, args.png):
            print(p)
        return
    from mujoco import viewer
    with viewer.launch_passive(m, d) as v:
        while v.is_running():
            mujoco.mj_step(m, d)
            v.sync()


if __name__ == "__main__":
    main()
