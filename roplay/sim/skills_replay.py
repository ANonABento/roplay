"""The twin skills' replay of rehearsed segments (a real run streams the rehearsal's own commands).

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from roplay.sim.skills_common import REPLAY_HOLD_MAX_S, REPLAY_START_TOL


class ReplaySkills:
    """SimSkills' _replay / _back_replay (a mixin: state and helpers are SimSkills')."""
    def _back_replay(self, seg: Optional[List[Dict[str, float]]], arm: str):
        """grab's `replay_back` for a real run: streams the rehearsed line in (`seg`, the rehearsed motion that ended
        at the grasp), reversed back to the pre-grasp (grab.reversed_line cuts it), through _replay -- only if it
        starts where the arm is commanded now. None without a segment."""
        if not seg:
            return None

        def back(samples):
            return self._replay(samples, arm, "back_off_replay") if samples else None

        back.seg = seg
        return back

    def _replay(self, seg: Optional[List[Dict[str, float]]], arm: str, kind: str,
                on_stage=None) -> Optional[Dict[str, float]]:
        """Stream a rehearsed segment (rehearse.rehearsed_segment) on this robot, if it starts where the arm
        is now (REPLAY_START_TOL): the arm's joints and every other arm / torso joint that moves in it.
        Samples with times ("_t", the rehearsal's commands) go out one per servo tick, the rehearsal's own
        timing (a pause in it is held as long); without, the waypoints are timed as any other path. The
        last waypoint, or None (nothing moved) when there's no segment for `arm` or it starts elsewhere."""
        ik = self.gp.iks[arm]
        if not seg or not all(j in seg[0] for j in ik.joints):
            return None
        from roplay.motion import timing
        from roplay.motion.jointplan import stream_joint_path

        body = list(self.P.groups.get("body", [])) if hasattr(self.P, "groups") else []
        others = [j for k in self.gp.iks.values() for j in k.joints if j not in ik.joints] + body
        js = list(ik.joints) + [j for j in others if j in seg[0] and any(abs(w[j] - seg[0][j]) > 1e-9 for w in seg)]
        now = dict(zip(js, self.r.commanded_positions(js), strict=True))
        off = max(abs(now[j] - seg[0][j]) for j in js)
        timed = "_t" in seg[0]
        how, k0 = "replay", 0
        if off > REPLAY_START_TOL:
            # the segment starts earlier on the rehearsed motion than where the arm is (a stage blended into the
            # one before it: the drop's lower recorded from the start of the carry it ran on from, while the
            # carry's own replay ended part way). Replay from the rehearsed sample the arm is at, if one is
            # within REPLAY_START_TOL: the rest of the same commands, never a path planned again (twin 12-06,
            # cube_right 3: the lower planned afresh from there left the 100 mrad tube on joint 2)
            Q = np.array([[w[j] for j in js] for w in seg], float)
            d = np.abs(Q - np.array([now[j] for j in js])).max(axis=1)
            k = int(np.argmin(d))
            if d[k] <= REPLAY_START_TOL and k < len(seg) - 1:
                how, k0, off = "replay_from", k, float(d[k])
        self.r._record(kind, how=how if off <= REPLAY_START_TOL else "replay_refused",
                       start_off_mrad=round(off * 1e3, 1), timed=timed, **({"from_sample": k0} if k0 else {}))
        if off > REPLAY_START_TOL:
            return None
        seg = seg[k0:]
        from roplay.robot.safety import project_to_safe

        # the twin overshoots caps by a hair (measured joints); a timed segment is the rehearsal's own commands, which
        # timing.stream already kept CLIP_HAIR inside: projected with the same hair, so a joint the rehearsal ran up
        # to its range is not cut short mid-motion (the default 2 mrad margin stopped a moving wrist in one tick:
        # 2-4.6 rad/s^2, twin 12-08)
        path = [project_to_safe(self.P, {j: w[j] for j in js}, margin=timing.CLIP_HAIR if timed else 0.002)
                for w in seg]
        Q = np.array([[now[j] for j in js]] + [[p[j] for j in js] for p in path], float)
        lim = timing.limits_for(self.r)  # (lim.cap: the cap this robot enforces now; a faster rehearsal is re-timed)
        steps = np.abs(np.diff(Q[1:], axis=0)).max(axis=1) if len(Q) > 2 else np.zeros(0)
        link = timing.link_for(self.r, js)
        fast_link = bool(link and len(Q) > 2 and float(np.max(link[0](Q[1:]))) > link[1] * lim.dt)
        from roplay.sim.rehearse import REST_STEP

        # replayed from part way (`replay_from`) where the rehearsal was already moving: the lead-in arrives at rest
        # and the next tick would be the rehearsal's full speed (a one-tick jump in speed): timed again instead
        mid_motion = bool(k0 and len(steps) and float(steps[0]) > REST_STEP)
        if not timed or fast_link or mid_motion or (len(steps) and float(steps.max()) > timing.SAFE_SHARE * lim.cap * lim.dt):
            # waypoints only (an older recording), or a step the rule wouldn't take (a vendor move in it, a link
            # point faster than NEAR's link speed here), or joined mid-motion: the same waypoints, timed as any other
            # path
            stream_joint_path(self.r, [now] + path)
            return {**dict(seg[-1]), **path[-1]}
        lead = timing.time_path(Q[:2], lim, link=link) if float(np.abs(Q[1] - Q[0]).max()) > 1e-9 else np.zeros((0, len(js)))
        ticks = list(lead)  # onto its first sample (it starts within REPLAY_START_TOL of here)
        stages = {}  # tick -> the stage the rehearsal began there (mid-motion): begun here at the same tick
        ts = [float(w["_t"]) for w in seg]
        for k, q in enumerate(Q[1:]):
            if k:  # a pause in the rehearsal (the arm held still): held as long here
                ticks += [Q[k]] * max(0, min(int(round((ts[k] - ts[k - 1]) / lim.dt)) - 1, int(REPLAY_HOLD_MAX_S / lim.dt)))
            if k and seg[k].get("_stage"):
                stages[len(ticks)] = seg[k]["_stage"]
            ticks.append(q)
        adv = timing.lookahead(self.r, js, ticks, lim)  # None unless the robot runs ahead of its plan (RealG2)
        C, P, off = (ticks, None, 0) if adv is None else adv
        for i in range(len(C)):
            if i - off in stages:  # (by the plan: the rehearsal's tick)
                st = stages[i - off]
                if on_stage is not None and str(st).count(":") >= 1:
                    on_stage(str(st).split(":")[1])  # (the caller's own stage hook, e.g. grab's)
                else:
                    self._doing(st)
            if adv is None:
                self.r.servo(js, [float(v) for v in C[i]])
            else:  # the commands run ahead of the rehearsed plan; RealG2 checks both
                self.r.servo(js, [float(v) for v in C[i]], plan=[float(v) for v in P[i]])
        self.r.end_servo()
        return {**dict(seg[-1]), **path[-1]}
