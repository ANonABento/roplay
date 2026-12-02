"""The brain's skills on the real robot, each real pick rehearsed first (A4).

`SimSkills` runs unchanged on `RealG2`, but on the robot nothing may move that hasn't passed in the
twin. Before every real pick, the scene the robot believes now (the items still on the table, where
it last put them) is rebuilt in a fresh twin at the robot's live joints, and the whole pick -> bin ->
home runs there (`roplay.sim.rehearse`). Only a clean pass (every step done, nothing but the item
touched) moves the real arm; otherwise the brain hears "couldn't do it safely" and nothing moves.

Grips learn from the robot (A3): every real try goes to the grip log ($ROPLAY_DATA/a3/grips.jsonl).
A grip that missed an item isn't rehearsed for it again, nor one that keeps failing on its kind,
and the real arm runs exactly the grip its rehearsal passed with.

A put-back (`place` on the table, after a change of mind) may only go to the spot the item was just
picked from: the arm reached it a moment ago and nothing else stood there. Any other spot on the
real table would be unrehearsed, so it's refused.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.sim.skills import SimSkills
from roplay.storage.schemas import Receipt


class RehearsedSkills(SimSkills):
    def __init__(self, robot, *a, arms=("right",), **kw):
        super().__init__(robot, *a, arms=list(arms), **kw)
        self.arm_names = list(arms)
        self.rehearsals: List[Dict] = []  # every rehearsal's summary, for the run log
        from roplay.motion.grip_log import GripLog, robot_log_path

        self.grip_log = GripLog(robot_log_path(), source="robot")

    def _scene_now(self):
        """The scene as the robot believes it now: items still on the table, at their mirror poses."""
        sc = self.r.scene
        table_h = next(iter(sc.venue.tables.values())).height
        items = []
        for it in sc.items:
            p = self.r.d.body(it.name).xpos
            if abs(p[2] - (table_h + (it.dims[1] if it.shape == "cylinder" else it.dims[2]) / 2)) > 0.03:
                continue  # not standing on the table (in the hand, in the bin): not part of this rehearsal
            items.append(it.model_copy(update={"pos": (float(p[0]), float(p[1]), float(p[2]))}))
        return sc.model_copy(update={"items": items})

    def rehearse_pick(self, item: str, avoid=()) -> Tuple[bool, str, Dict]:
        from roplay.sim.rehearse import rehearse, summary

        names = list(self.P.joints)
        joints = dict(zip(names, self.r.joint_positions(names), strict=True))
        scene = self._scene_now()
        if not any(i.name == item for i in scene.items):
            return False, f"{item} isn't standing on the table as far as I know", {}
        out = rehearse(scene, item, joints, torso=False, arms=self.arm_names, avoid=sorted(avoid))
        grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
        rec = {"item": item, "ok": bool(out.get("ok")), "why": out.get("why"), "hits": out.get("hits", []),
               "grip": grip, "avoided": sorted(avoid), "summary": summary(out)}
        self.rehearsals.append(rec)
        self.r._record("rehearsal", **rec)
        return rec["ok"], str(out.get("why")), rec

    def go_to(self, place: str) -> Receipt:
        """The robot stands still (demo 1): going to where it already is is done at once; anywhere
        else is refused as a receipt. RealG2 raises on any drive (a safety stop), and the brain
        does call go_to(table) when it's already there (robot 2026-12-01: the run stopped)."""
        t0 = self.r.now()
        if place == self.at:
            return self._rc("go_to", "done", f"Already at the {place}.", t0, data={"at": place})
        return self._rc("go_to", "refused", f"Can't go to {place}: I stay at the {self.at} (I don't drive yet).", t0)

    def pick(self, obj) -> Receipt:
        t0 = self.r.now()
        ok, why, rec = self.rehearse_pick(obj.object_id, self._avoid(obj))
        if not ok:
            return self._rc("pick", "failed", f"The twin rehearsal of picking {obj.object_id} failed ({why}), so the "
                                              f"real arm didn't try. Nothing moved.", t0, stage="plan",
                            data={"rehearsal": rec})
        self.only_grip = rec["grip"]  # the real arm runs the grip that passed, nothing else
        r = super().pick(obj)
        r.data = dict(r.data or {}, rehearsal=rec)
        return r

    def _surface_spots(self, where: str):
        spots, touch, what = super()._surface_spots(where)
        if where == "tray":
            return spots, touch, what
        back: Optional[np.ndarray] = self.held.picked_from if self.held is not None else None
        if back is None or not spots or not np.allclose(spots[0], back):
            return [], touch, what  # only where it came from: any other real spot is unrehearsed
        return [spots[0]], touch, what
