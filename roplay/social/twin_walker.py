"""A procedural person for `twin_person.TwinPerson` when the CMU mocap clips are not on this machine
(`twin_person.CMU_DIR`; the desktop has none, and no network to fetch them): a standing pose and a walk along
waypoints, made from body proportions, in roplay.rally.human's joint order. The same capsule body, face and
`Choreography` as the mocap person, so the head camera and the LiDARs see the same kind of thing; only the motion
is synthetic (legs and arms swing in a simple gait, no sway).

    frames = walk_frames([(3, -2), (3, 2)], speed=1.0)      # (T, J, 3), FPS
    ch = Choreography(); ch.add("walk", 0.0, frames, FPS)
    person = TwinPerson(ch)                                  # SimRobot(scene_extras=[person.add_to]) ...

Numbers: an adult of HEIGHT (heights of the joints as fractions of the stature: Drillis & Contini 1966, the
segment-length table in Winter, Biomechanics and Motor Control of Human Movement, 4th ed., fig. 4.1), a walk at
`speed` with STRIDE_M per stride (Winter: ~1.4 m at 1.2-1.4 m/s; ours scales the cadence with the speed).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally.human import J, JOINTS

FPS = 20.0  # frames per s of the made-up clips (the head feed runs at 10 Hz; the tracker's ticks at 20 Hz)
HEIGHT = 1.75  # m, the person's stature
# joint heights over the floor as fractions of the stature (Drillis & Contini via Winter fig. 4.1)
FRAC = {"eye": 0.936, "ear": 0.920, "nose": 0.91, "sho": 0.818, "elb": 0.630, "wri": 0.485, "hand": 0.43,
        "hip": 0.530, "knee": 0.285, "ank": 0.039}
HALF_WIDTH = {"sho": 0.129, "hip": 0.095, "ear": 0.04, "eye": 0.032}  # fractions of the stature, sideways (Winter)
FACE_FWD = 0.05  # fraction of the stature: the nose / eyes ahead of the ears
STRIDE_M = 1.4  # m per stride (two steps) at an easy walk (Winter ch. 4)
LEG_SWING = 0.35  # rad, the thigh's swing either way at an easy walk (Winter: hip flexion range ~40 deg)
ARM_SWING = 0.3  # rad, the arms' swing (opposite the legs)


def _stand_local(height: float = HEIGHT) -> np.ndarray:
    """The joints standing, facing +x, hip centre over the origin (person frame: x forward, y left, z up)."""
    P = np.full((len(JOINTS), 3), np.nan)

    def put(name, x, y, frac):
        P[J[name]] = (x * height, y * height, frac * height)
    for s, sign in (("l", 1.0), ("r", -1.0)):
        put(f"{s}_sho", 0.0, sign * HALF_WIDTH["sho"], FRAC["sho"])
        put(f"{s}_elb", 0.0, sign * (HALF_WIDTH["sho"] + 0.01), FRAC["elb"])
        put(f"{s}_wri", 0.0, sign * (HALF_WIDTH["sho"] + 0.01), FRAC["wri"])
        for k, dy in (("index", -0.01), ("middle", 0.0), ("pinky", 0.012)):
            put(f"{s}_{k}", 0.01, sign * (HALF_WIDTH["sho"] + 0.01 + dy), FRAC["hand"])
        put(f"{s}_hip", 0.0, sign * HALF_WIDTH["hip"], FRAC["hip"])
        put(f"{s}_knee", 0.0, sign * HALF_WIDTH["hip"], FRAC["knee"])
        put(f"{s}_ank", 0.0, sign * HALF_WIDTH["hip"], FRAC["ank"])
        put(f"{s}_ear", 0.0, sign * HALF_WIDTH["ear"], FRAC["ear"])
        put(f"{s}_eye", FACE_FWD, sign * HALF_WIDTH["eye"], FRAC["eye"])
    put("nose", FACE_FWD + 0.005, 0.0, FRAC["nose"])
    return P


def _gait(P: np.ndarray, phase: float, amount: float, height: float) -> np.ndarray:
    """The standing pose with the legs and arms swung at gait `phase` (rad), `amount` 0..1 of a full swing."""
    Q = P.copy()
    thigh = (FRAC["hip"] - FRAC["knee"]) * height
    shin = (FRAC["knee"] - FRAC["ank"]) * height
    upper = (FRAC["sho"] - FRAC["elb"]) * height
    fore = (FRAC["elb"] - FRAC["wri"]) * height
    for s, sgn in (("l", 1.0), ("r", -1.0)):
        a = sgn * amount * LEG_SWING * math.sin(phase)
        knee_bend = amount * 0.25 * max(0.0, -math.sin(phase) * sgn)  # the back leg's knee bends
        hip = Q[J[f"{s}_hip"]]
        knee = hip + [thigh * math.sin(a), 0.0, -thigh * math.cos(a)]
        b = a - knee_bend
        ank = knee + [shin * math.sin(b), 0.0, -shin * math.cos(b)]
        Q[J[f"{s}_knee"]], Q[J[f"{s}_ank"]] = knee, ank
        arm = -sgn * amount * ARM_SWING * math.sin(phase)
        sho = Q[J[f"{s}_sho"]]
        elb = sho + [upper * math.sin(arm), 0.0, -upper * math.cos(arm)]
        wri = elb + [fore * math.sin(arm * 1.3), 0.0, -fore * math.cos(arm * 1.3)]
        d = wri - Q[J[f"{s}_wri"]]
        Q[J[f"{s}_elb"]], Q[J[f"{s}_wri"]] = elb, wri
        for k in ("index", "middle", "pinky"):
            Q[J[f"{s}_{k}"]] = Q[J[f"{s}_{k}"]] + d
    lift = min(Q[J["l_ank"], 2], Q[J["r_ank"], 2]) - FRAC["ank"] * height  # the lower foot on the floor
    Q[:, 2] -= lift
    return Q


def _to_world(P: np.ndarray, xy: Tuple[float, float], yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return P @ R.T + [xy[0], xy[1], 0.0]


def standing_frames(spot: Tuple[float, float], face_yaw: float, seconds: float = 1.0,
                    height: float = HEIGHT) -> np.ndarray:
    """Standing still at `spot` facing `face_yaw`: (T, J, 3)."""
    P = _to_world(_stand_local(height), spot, face_yaw)
    return np.repeat(P[None], max(2, int(round(seconds * FPS)) + 1), axis=0)


def walk_frames(points: Sequence[Tuple[float, float]], speed: float = 1.0, height: float = HEIGHT,
                face_end: Optional[float] = None, pauses: Sequence[Tuple[int, float]] = ()) -> np.ndarray:
    """Walking through `points` at `speed` m/s, turning at each, standing `pauses` ((at point index, s)) on the way;
    at the end standing, facing `face_end` (None: the last leg's heading). (T, J, 3)."""
    P0 = _stand_local(height)
    out: List[np.ndarray] = []
    phase, heading = 0.0, 0.0
    pause = dict(pauses)
    rate = 2 * math.pi * speed / STRIDE_M  # rad of gait phase per s
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        for _ in range(int(round(pause.get(i, 0.0) * FPS))):
            out.append(_to_world(P0, a, heading))
        n = max(1, int(round(math.dist(a, b) / speed * FPS)))
        for k in range(n):
            f = k / n
            xy = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            out.append(_to_world(_gait(P0, phase, 1.0, height), xy, heading))
            phase += rate / FPS
    end = points[-1]
    out.append(_to_world(P0, end, heading if face_end is None else face_end))
    out.append(out[-1])
    return np.stack(out)


def hip_xy(frame: np.ndarray) -> Tuple[float, float]:
    """The person's floor position (between the hips): the truth a tracker is graded on."""
    c = 0.5 * (frame[J["l_hip"]] + frame[J["r_hip"]])
    return float(c[0]), float(c[1])


def park(person, m, d) -> None:
    """Send a TwinPerson's bodies out of the scene (the person stepped away)."""
    from roplay.social.twin_person import PARK

    for name in list(person.names) + list(_face_names()):
        mid = m.body_mocapid[m.body(person.prefix + name).id]
        d.mocap_pos[mid] = PARK


def _face_names():
    from roplay.social.twin_person import FACE

    return FACE.keys()
