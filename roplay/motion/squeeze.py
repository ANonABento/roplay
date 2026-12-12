"""How hard the fingers hold an item: the squeeze after the first stall, from the item's weight and rigidity.

    sq = for_item(scene_item)          # Squeeze(depth_m=0.0056, force_n=25.0, ...) for a full can
    tool.grasp(width, expect_m=..., squeeze_m=sq.depth_m)

The OmniPicker has no force command (roplay.embodiment.end_effector.ParallelGripper): it closes in steps until the
fingers stall on the item. Stopping at that first stall leaves whatever command lag the last step happened to give,
1.5-3.8 mm, and the squeeze with it: ~8-19 N in the twin. Robot 12-12 11:36: a full can (0.37 kg) stopped at a 2.3 mm
lag and slipped out at the lift; the twin had rehearsed the same grip at a 3.8 mm lag (the eyes' can was 6 mm wider)
and held it (docs/research/pick_fixes_1212.md section 1). So after the first stall the fingers keep closing by a depth
chosen here, the same in the twin and on the robot:

    the squeeze needed   N = SAFETY x m (g + LIFT_ACCEL) / (2 mu)    (two pads, friction mu each)
    the depth for it     N / (the drive's squeeze per mm of command lag), capped by the drive's saturation,
                         by RIGIDITY_MAX_M for the item's rigidity, and never more than the gripper's
                         SQUEEZE_SHARE_MAX of the reading (never shut on a thin item)

m: the heavy end of the item's mass band (mass + 1 std: the eyes' band, roplay/perception/eyes/physics.py); mu: the
grip's friction (g2_model.grip_mu: the item's own, never above the pads'); rigidity: the object library's tag for the
item's category (configs/library/objects/categories.yaml: rigid | deformable | soft), matched on its names. A heavy
rigid item gets a firm squeeze; a light or soft one stays at the stall (an empty can: 0.015 kg asks for ~1 N, under
the lag the stall already has -- a fixed 6 mm squeeze dented one, robot 2026-11-28).

Every number below says where it came from (PROVENANCE). The twin guesses are for the robot to replace: the force
gauge at the stall (docs/robot_day_runbook.md section L, "command 2 / 5 / 12 mm inside contact") gives the real
squeeze per mm and where it saturates; the can depth sweep (docs/research/can_slip_1211.md section 6) and a full-can
hold with this squeeze say whether SAFETY is enough.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, Optional, Sequence, Tuple

G = 9.81
SAFETY = 4.0  # x the weight-and-lift load the two pads' friction must carry
LIFT_ACCEL_M_S2 = 2.0  # the lift's and the carry's accelerations on top of g
RIGIDITY_MAX_M = {"rigid": 0.006, "deformable": 0.0025, "soft": 0.001}  # most squeeze past the stall, by rigidity
UNKNOWN_RIGIDITY = "deformable"  # no category matched its names: as if it might give

PROVENANCE = {
    "SAFETY": "twin guess 2026-12-12: the 12-12 can grip (side, 36 mm above the centre, mu 0.4, 0.385 kg) slipped in "
              "the twin at 8-12 N a finger and held at 12-19 N (pick_fixes_1212.md section 1): ~2.5-4 x the static "
              "load; 4 = the top of that. Robot: a full-can hold at this squeeze (can depth sweep, can_slip_1211 s6)",
    "LIFT_ACCEL_M_S2": "twin guess 2026-12-12 (the lift and the carry's corners; unmeasured on the robot)",
    "RIGIDITY_MAX_M": "twin guess 2026-12-12: rigid = the twin drive's saturation (~5.6 mm of lag = 3.75 N*m, ~25 N); "
                      "deformable / soft kept near the stall (robot 11-28: a fixed 6 mm squeeze dented an empty can). "
                      "Robot: the force gauge (runbook L) and a squeeze on a paper cup / sock roll",
    "squeeze_per_mm": "twin model: g2_model GRIP_KP over the reading's metres per radian x grip_draws.SQUEEZE_N_PER_NM "
                      "(~4.4 N/mm; the 12-12 replay read 4.7-5.3 N/mm at its stalls), capped at grip_torque_nm. "
                      "UNMEASURED on the robot (AgiBot gives 30 N max): runbook L's force gauge at 2 / 5 / 12 mm",
}


def enabled() -> bool:
    """The squeeze past the stall: on unless env ROPLAY_GRIP_SQUEEZE is 0 / off (then the close stops at the first
    stall, as before 12-12)."""
    import os

    return os.environ.get("ROPLAY_GRIP_SQUEEZE", "1").strip().lower() not in ("0", "off", "false", "no")


@dataclass
class Squeeze:
    depth_m: float  # command this far inside the stall reading (0: stay at the stall)
    force_n: float  # the squeeze per finger the twin's drive gives at that depth
    need_n: float  # what the item's weight asks for (SAFETY included)
    mass_kg: float  # the mass it was sized for (the band's heavy end)
    mu: float
    rigidity: str
    rigidity_src: str
    capped_by: str  # "" | "rigidity" | "drive" | "thin item"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("depth_m", "force_n", "need_n", "mass_kg", "mu"):
            d[k] = round(float(d[k]), 4)
        return d


def drive(profile=None, end_effector: Optional[str] = None) -> Tuple[float, float]:
    """(squeeze per metre of command lag in N/m, the most it squeezes in N) of the gripper's drive, as the twin
    models it (g2_model's current grip contact). The reading <-> joint scale comes from the gripper spec."""
    from roplay.sim.g2_model import current_grip
    from roplay.sim.grip_draws import SQUEEZE_N_PER_NM

    m_per_rad = 0.150
    if profile is not None:
        specs = getattr(profile, "end_effectors", {}) or {}
        spec = specs.get(end_effector) if end_effector else next(iter(specs.values()), None)
        if spec is not None and getattr(spec, "m_per_unit", None):
            m_per_rad = abs(float(spec.m_per_unit))
    gc = current_grip()
    return float(gc.grip_kp) / m_per_rad * SQUEEZE_N_PER_NM, float(gc.grip_torque_nm) * SQUEEZE_N_PER_NM


@lru_cache(maxsize=256)
def _rigidity(names: Tuple[str, ...]) -> Tuple[str, str]:
    from roplay.library import load_objects
    from roplay.perception.eyes.physics import match_kind

    cats = load_objects().categories
    for n in names:
        hit = match_kind(n) if n else None
        if hit is not None and hit[0] in cats:
            c = cats[hit[0]]
            return c.rigidity.value, f"library {hit[0]} ({c.rigidity.provenance}) via {n!r}"
    return UNKNOWN_RIGIDITY, "no category matched: " + ", ".join(repr(n) for n in names if n)


def rigidity_of(names: Sequence[str]) -> Tuple[str, str]:
    """(rigid | deformable | soft, where that came from) for an item called `names` (kind, what the eyes / the
    person called it): the object library's category tag; none matched: UNKNOWN_RIGIDITY."""
    try:
        return _rigidity(tuple(str(n) for n in names if n))
    except Exception as e:  # noqa: BLE001 -- a broken library never fails a pick: the cautious tag
        return UNKNOWN_RIGIDITY, f"library not read ({type(e).__name__})"


def plan_squeeze(mass_kg: float, mu: float, rigidity: str, rigidity_src: str = "", profile=None,
                 end_effector: Optional[str] = None, stall_m: Optional[float] = None) -> Squeeze:
    """The squeeze for an item of `mass_kg` (its band's heavy end), grip friction `mu`, `rigidity`. `stall_m`: the
    reading it will stall at, if known (bounds the depth for a thin item; the gripper applies the same bound at the
    stall it reads)."""
    per_m, most = drive(profile, end_effector)
    mu = max(float(mu), 0.05)
    need = SAFETY * max(float(mass_kg), 0.0) * (G + LIFT_ACCEL_M_S2) / (2.0 * mu)
    depth, capped = need / per_m, ""
    sat = most / per_m
    if depth > sat:
        depth, capped = sat, "drive"
    cap = RIGIDITY_MAX_M.get(rigidity, RIGIDITY_MAX_M[UNKNOWN_RIGIDITY])
    if depth > cap:
        depth, capped = cap, "rigidity"
    from roplay.embodiment.end_effector import ParallelGripper

    share = ParallelGripper.SQUEEZE_SHARE_MAX
    if stall_m is not None and depth > share * stall_m:
        depth, capped = share * stall_m, "thin item"
    return Squeeze(depth_m=depth, force_n=min(depth * per_m, most), need_n=need, mass_kg=float(mass_kg), mu=mu,
                   rigidity=rigidity, rigidity_src=rigidity_src, capped_by=capped)


def for_item(item, profile=None, end_effector: Optional[str] = None, stall_m: Optional[float] = None) -> Squeeze:
    """The squeeze for a scene item (roplay.sim.scene.Item: mass, mass_std, friction, rigidity, kind, aka)."""
    from roplay.sim.g2_model import grip_mu

    mass = float(item.mass) + float(getattr(item, "mass_std", None) or 0.0)
    rig = getattr(item, "rigidity", None)
    src = "the scene's"
    if rig not in RIGIDITY_MAX_M:
        rig, src = rigidity_of([item.kind, *(getattr(item, "aka", None) or [])])
    return plan_squeeze(mass, grip_mu(getattr(item, "friction", None)), rig, src, profile, end_effector, stall_m)
