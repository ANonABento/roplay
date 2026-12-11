"""Demo 1's bar in the twin, made realistic: the second bench, next to `three_twin` (which stays the ideal,
"mechanics" bench). Same harness (`three_twin.run`: TableLive + RealG2 over a hardware twin + RehearsedSkills
+ the eyes' geometry + the drop check), with the five ideal parts swapped for measured or drawn ones
(docs/research/demo1_realistic_bench.md):

  sensors     depth holes by material on the twin's head depth (shiny: the real cans' 11-43 % of the mask
              without depth, 12-04/05 looks; dark and clear: assumed, flagged), the hardware twin's sensor
              noise on (the drop check sees it), an optional head-pose error (the frames are rendered from a
              head that is off by a drawn angle, the eyes are told the nominal one)
  perception  the eyes' masks no longer exact: a target whose look gives no usable target at the measured rate
              (9.3 % of 43 labelled real looks, scripts/eyes_score.py: 3 "no item after tidy", 1 asked), items
              missed at the measured rate (2.4 %), every mask's outline moved / grown / shrunk by a pixel or two
              (the real looks' 2.4 mm mean centre error). The wrong ITEM was never chosen in those 43 looks, so
              `p_wrong_item` is 0 by default (a sensitivity knob). SAM 3 itself is not run on twin renders (see the doc)
  scenes      five kinds (can, bottle, paper cup, cube, sock roll; size jitter, colours incl. dark ones), three
              asked for + one or two clutter neighbours, placed anywhere in a box both arms reach from, 7 cm
              apart (not 10) and with no reach pre-check; the bin moved within the robot days' recorded spots
  decider     scripted, with the measured error rates: each item word misheard at 12.5 % (live STT menu words
              87.5 %, docs/voice_models.md) -> another kind's word, and each fetch call wrong at 2.3 % (Gemma 4
              26B-A4B NVFP4 bake-off, 97.7 % of calls right, results/bakeoff) -> a wrong item word. No LLM (no
              offline decider server here: one heavy process at a time on the shared Mac)
  read-back   (--readback) the order is read back before anything moves and a simulated person answers it
              (roplay.orchestrator.readback_sim.Person: notices a wrong word at 0.9, corrects it -- the correction
              misheard at 12.5 % too -- docs/research/order_readback.md). Its draws come from a generator of its
              own, so the scene's perception draws stay the ones the run without read-back gets
  arm         the hardware twin answers like the measured real arm (SimRobot.use_measured_arm_response: command
              dead time + the fitted D term, docs/research/arm_lag_fit.md); the rehearsal twin is unchanged

    python -m roplay.orchestrator.realistic_twin --seeds 0 1 ... 9 --table both --out results/demo1_realistic
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

POOL = ("can", "bottle", "paper cup", "cube", "sock roll")
# material per kind (+ dark for a dark colour): drives the depth holes on the item's pixels
MATERIAL = {"can": "shiny", "bottle": "clear", "paper cup": "matte", "cube": "matte", "sock roll": "matte"}
COLOURS = {"can": [[0.85, 0.1, 0.1, 1], [0.1, 0.35, 0.8, 1], [0.08, 0.08, 0.08, 1]],
           "bottle": [[0.75, 0.85, 0.9, 1]],
           "paper cup": [[0.95, 0.95, 0.95, 1], [0.95, 0.8, 0.1, 1]],
           "cube": [[0.95, 0.95, 0.95, 1], [0.08, 0.08, 0.08, 1], [0.1, 0.6, 0.3, 1]],
           "sock roll": [[0.2, 0.6, 0.6, 1], [0.08, 0.08, 0.08, 1], [0.1, 0.35, 0.8, 1]]}
# share of an item's depth pixels lost, by material. shiny: the three real can looks (0.107, 0.255, 0.426 of the
# target mask, out/eyes_score.json), drawn uniformly over that range. matte: the 34 real cube looks average 5 %,
# about what the twin's generic holes + edge drops give already: nothing extra. dark / clear: NOT MEASURED on our
# robot (assumed from the vendor note "holes on shiny/clear things", docs/vision_plan.md): 0.3 and 0.6.
HOLES = {"shiny": (0.107, 0.426), "matte": (0.0, 0.0), "dark": (0.3, 0.3), "clear": (0.6, 0.6)}
# where items go: a box both arms reach from at these tables (three_twin.REACH is the right arm's; the left's
# is its mirror across y ~ -0.05), no reach pre-check
PLACE = ((0.56, 0.82), (-0.30, 0.22))
GAP = 0.07  # m between items' sides: random_tabletop's "room for the fingers" (three_twin: 0.10; 0.05 on a first try: most picks refused as too close)
# the bin's centre on the robot days' tables (x 0.92-1.05, y -0.35-0.01 over 60 recorded scene files on the
# table top; data/robot/a1/*/scene*.yaml, a4/demo_table.yaml, the 12-04/05 eyes looks)
BIN_X, BIN_Y = (0.92, 1.02), (-0.32, 0.0)
# measured rates (see the module doc)
P_NO_TARGET = 4 / 43
P_MISS_ITEM = 1 / 42
P_MISHEAR = 0.125
P_CALL_WRONG = 0.023


def _arm_spheres(base, joints) -> List:
    """The arms and grippers at the start pose as (centre xyz, bounding radius) per collision geom."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(base), start_joints=joints, sensor_noise=False)
    out = []
    for g in range(r.m.ngeom):
        if r.m.geom_contype[g] == 0 and r.m.geom_conaffinity[g] == 0:
            continue
        name = r.m.body(r.m.geom_bodyid[g]).name
        if name.startswith(("arm_", "gripper_")):
            out.append((r.d.geom_xpos[g].copy(), float(r.m.geom_rbound[g])))
    return out


def material(kind: str, rgba) -> str:
    if sum(rgba[:3]) / 3 < 0.2:
        return "dark"
    return MATERIAL.get(kind, "matte")


class Realism:
    """The realistic parts `three_twin.run(realism=...)` takes in place of its ideal ones."""

    def __init__(self, head_err_rad: float = 0.0, p_no_target: float = P_NO_TARGET, p_miss_item: float = P_MISS_ITEM,
                 p_wrong_item: float = 0.0, mask_px: int = 2, p_mishear: float = P_MISHEAR,
                 p_call_wrong: float = P_CALL_WRONG, measured_arm: bool = True, hw_noise: bool = True,
                 p_notice: Optional[float] = None):
        self.head_err_rad, self.p_no_target, self.p_miss_item = head_err_rad, p_no_target, p_miss_item
        self.p_wrong_item, self.mask_px = p_wrong_item, mask_px
        self.p_mishear, self.p_call_wrong = p_mishear, p_call_wrong
        self.measured_arm, self.hw_noise = measured_arm, hw_noise
        self.p_notice = p_notice  # None: the Person's default (0.9)
        self.rng = np.random.default_rng(0)
        self.person = None  # the read-back's simulated person (made with the decider)
        self.side_rng = np.random.default_rng(0)  # the person's and the read-back look's draws (own generator)
        self._words: List[str] = []
        self.events: List[Dict] = []  # every injected error, for the failure split
        self.arm: Dict = {}

    def describe(self) -> Dict:
        return {k: getattr(self, k) for k in ("head_err_rad", "p_no_target", "p_miss_item", "p_wrong_item", "mask_px",
                                               "p_mishear", "p_call_wrong", "measured_arm", "hw_noise", "p_notice")} | {
            "events": self.events + (self.person.events if self.person is not None else []),
            "arm_response": {k: list(v) for k, v in self.arm.items()}}

    # --- the scene ------------------------------------------------------------------------------------
    def scene(self, table: str, seed: int):
        from roplay.orchestrator.three_twin import TABLES
        from roplay.sim.tabletop import KINDS, ItemMeas, _radius, load

        self.rng = np.random.default_rng(7000 + seed + 500 * sorted(TABLES).index(table))  # a scene per (table, seed)
        self.side_rng = np.random.default_rng(90000 + seed + 500 * sorted(TABLES).index(table))
        rng = self.rng
        path, jpath = TABLES[table]
        base = load(path).model_copy(update={"items": [], "obstacles": [], "views": []})
        b = base.bin.model_copy(update={"x": float(rng.uniform(*BIN_X)), "y": float(rng.uniform(*BIN_Y))})
        base = base.model_copy(update={"bin": b})
        joints = json.loads(Path(jpath).read_text())
        arm = _arm_spheres(base, joints)
        kinds = [str(k) for k in rng.permutation(POOL)]
        n_clutter = int(rng.integers(1, 3))
        items: List = []
        for kind in kinds:  # in a random order, until 3 asked + the clutter stand (a kind with no room is skipped)
            if len(items) >= 3 + n_clutter:
                break
            shape, dims, mass = KINDS[kind]
            dims = [float(d * rng.uniform(0.92, 1.08)) for d in dims]
            cols = COLOURS[kind]
            rgba = cols[int(rng.integers(len(cols)))]
            for _ in range(200):
                x, y = float(rng.uniform(*PLACE[0])), float(rng.uniform(*PLACE[1]))
                it = ItemMeas(name=f"{kind.replace(' ', '_')}_0", kind=kind, shape=shape, dims=dims, x=x, y=y,
                              yaw=float(rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0, mass=mass, rgba=list(rgba))
                if x < base.table.near_x + _radius(it) + 0.03:
                    continue
                if any(math.hypot(x - o.x, y - o.y) < _radius(it) + _radius(o) + GAP for o in items):
                    continue
                c, s = math.cos(b.yaw), math.sin(b.yaw)
                u, v = c * (x - b.x) + s * (y - b.y), -s * (x - b.x) + c * (y - b.y)
                if abs(u) < b.size[0] / 2 + _radius(it) + 0.03 and abs(v) < b.size[1] / 2 + _radius(it) + 0.03:
                    continue
                top = base.table.height + (dims[1] if shape == "cylinder" else dims[2])
                if any(math.hypot(x - p[0], y - p[1]) < _radius(it) + rb + 0.03 and p[2] - rb < top + 0.03
                       for p, rb in arm):  # nobody puts a thing under the robot's resting hand
                    continue
                items.append(it)
                break
        self._words = [it.kind for it in items[:3]]
        return base.model_copy(update={"items": items}), joints

    def words(self, meas) -> List[str]:
        if not self._words:  # a kept scene: the first three items are the ones asked for
            self._words = [it.kind for it in meas.items[:3]]
        return list(self._words)

    def request(self, words: List[str]) -> str:
        return f"Put the {words[0]}, the {words[1]} and the {words[2]} in the bin, please."

    # --- the hardware twin ------------------------------------------------------------------------------
    def setup_hw(self, hw, meas, seed: int) -> None:
        self.meas = meas
        self.events = []
        if self.measured_arm:
            self.arm = hw.use_measured_arm_response()

    def drop_check_depth(self, hw, img: np.ndarray) -> np.ndarray:
        """The drop check's head depth frame from the hardware twin, with the items' material holes."""
        try:
            return material_holes(hw, self._world_now(hw), img, "head_depth", self.rng)
        except Exception:  # noqa: BLE001 -- the realism layer never breaks the bench
            return img

    def _world_now(self, hw):
        return self.meas

    # --- the eyes -----------------------------------------------------------------------------------------
    def eyes(self, world, out: str):
        return RealisticEyes(world, out, self)

    # --- the decider ----------------------------------------------------------------------------------------
    def decider(self, decide, words: List[str]):
        from roplay.orchestrator.decider import Decision

        heard = {}
        for w in words:  # what the STT gives the decider for each item word of the request (once, at the order)
            if self.rng.random() < self.p_mishear:
                other = [k for k in POOL if k != w]
                heard[w] = other[int(self.rng.integers(len(other)))]
                self.events.append({"kind": "mishear", "said": w, "heard": heard[w]})
            else:
                heard[w] = w

        from roplay.orchestrator.readback_sim import Person

        kw = {} if self.p_notice is None else {"p_notice": self.p_notice}
        self.person = Person(words, self.side_rng, p_mishear=self.p_mishear, p_call_wrong=self.p_call_wrong,
                             pool=POOL, **kw)
        self._heard = heard

        def wrapped(msgs):
            if self.person.correction is not None:  # the person corrected the read-back: the order written again
                c, self.person.correction = self.person.correction, None
                return Decision("Got it.", "order", {"items": ", ".join(c)})
            d = decide(msgs)
            if d.tool == "order":
                return Decision(d.say, "order", {"items": ", ".join(self._heard[w] for w in words)})
            if d.tool == "fetch" and self.rng.random() < self.p_call_wrong:
                w = str(d.args.get("item", ""))
                other = [k for k in POOL if k != w]
                bad = other[int(self.rng.integers(len(other)))]
                self.events.append({"kind": "decider_wrong", "meant": w, "fetched": bad})
                return Decision(d.say, "fetch", {"item": bad})
            return d

        return wrapped

    # --- the read-back's person ------------------------------------------------------------------------------
    def answer(self, line: str, pending) -> str:
        """The simulated person's answer to what the robot said (roplay.orchestrator.readback_sim.Person)."""
        return self.person.answer(line, pending)

    def again(self) -> None:
        """The robot asked to hear the order again: the whole request, each word heard afresh."""
        self._heard = {w: self.person.hear(w, "again") for w in self._heard}


def material_holes(robot, meas, depth: np.ndarray, camera: str, rng) -> np.ndarray:
    """Drop each item's depth pixels by its material (HOLES): a smooth random field over the image, the item's
    lowest share of it set to 0 (irregular blobs, as the real holes look)."""
    from roplay.perception.eyes.twin import TwinSegmenter
    from roplay.sim.sensors import _smooth_field

    enc = TwinSegmenter(robot, meas, camera=camera).encode(np.zeros(depth.shape[:2] + (3,), np.uint8))
    out = depth.copy()
    field = _smooth_field(depth.shape[0], depth.shape[1], 6, rng)
    for it in meas.items:
        mk = enc["masks"].get(it.name)
        if mk is None or not mk.any():
            continue
        lo, hi = HOLES[material(it.kind, it.rgba)]
        frac = float(rng.uniform(lo, hi))
        if frac <= 0:
            continue
        cut = np.quantile(field[mk], frac)
        out[mk & (field <= cut)] = 0
    return out


class NoisySegmenter:
    """TwinSegmenter's masks with the real looks' errors: an item missed now and then, every outline a pixel
    or two off (moved, grown or shrunk)."""

    def __init__(self, seg, rz: "Realism"):
        self.seg, self.rz = seg, rz

    def encode(self, rgb):
        from scipy import ndimage

        enc = self.seg.encode(rgb)
        rng, px = self.rz.rng, self.rz.mask_px
        masks = {}
        for n, mk in enc["masks"].items():
            if n != "bin" and rng.random() < self.rz.p_miss_item:
                self.rz.events.append({"kind": "item_missed", "item": n})
                continue
            k = int(rng.integers(-px, px + 1))
            if k > 0:
                mk = ndimage.binary_dilation(mk, iterations=k)
            elif k < 0:
                er = ndimage.binary_erosion(mk, iterations=-k)
                mk = er if er.sum() > 20 else mk
            dy, dx = (int(round(v)) for v in rng.normal(0, px / 2, 2))
            mk = np.roll(np.roll(mk, dy, axis=0), dx, axis=1)
            masks[n] = mk
        enc["masks"] = masks
        return enc

    def boxes(self, enc, boxes, points=None):
        return self.seg.boxes(enc, boxes, points)

    def text(self, enc, phrase, threshold=0.3):
        return self.seg.text(enc, phrase, threshold)


_LOOK_LOCK = threading.Lock()


class RealisticEyes:
    """TwinEyes with the realistic sensors and perception: its look() runs with the eyes' twin render, segmenter
    and find swapped for the noisy ones (module attributes, under a lock, only for the look)."""

    def __init__(self, world, out, rz: Realism):
        from roplay.runtime.g2.eyes_look import TwinEyes

        self.inner = TwinEyes(world, out=out)
        self.rz = rz

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def find_words(self, phrases):
        """The read-back's one look for several words (TwinEyes.find_words), with the realistic sensors and
        masks (depth holes, mask noise, an item missed at 1/42) drawn from the side generator -- the look's own
        draws stay the run's. No "no usable target" draw: that 9.3 % is about choosing a target to grip (tidy,
        "no item after tidy"), not about whether a word is on the table (an assumption)."""
        from roplay.perception.eyes import twin as T

        rz = self.rz
        tl0, seg0 = T.twin_look, T.TwinSegmenter

        def twin_look(meas, start, seed=0):
            r, frames = tl0(meas, start, seed)
            try:
                frames.depths = [material_holes(r, meas, d, "head_depth", rz.rng) for d in frames.depths]
            except Exception:  # noqa: BLE001
                pass
            return r, frames

        def segmenter(r, meas, camera="head_color"):
            return NoisySegmenter(seg0(r, meas, camera), rz)

        with _LOOK_LOCK:
            main_rng, main_ev = rz.rng, rz.events
            rz.rng, rz.events = rz.side_rng, []
            T.twin_look, T.TwinSegmenter = twin_look, segmenter
            try:
                return self.inner.find_words(phrases)
            finally:
                T.twin_look, T.TwinSegmenter = tl0, seg0
                ev, rz.rng, rz.events = rz.events, main_rng, main_ev
                rz.events += [dict(e, during="readback look") for e in ev]

    def look(self, phrase: str, **kw):
        """kw: a closer look's (aim, frames, timeout_s: roplay.runtime.g2.closer_look), passed on to TwinEyes."""
        from roplay.perception.eyes import objects as O
        from roplay.perception.eyes import twin as T
        from roplay.perception.eyes.objects import Hit

        rz = self.rz
        tl0, seg0, find0 = T.twin_look, T.TwinSegmenter, O.find

        def twin_look(meas, start, seed=0, frames=1):
            s = dict(start)
            if rz.head_err_rad > 0:  # the head is off by this much; the frames say it is where it was told to be
                e = rz.rng.normal(0, rz.head_err_rad, 2)
                s["idx13_head_joint3"] = s.get("idx13_head_joint3", 0.0) + float(e[0])
                s["idx11_head_joint1"] = s.get("idx11_head_joint1", 0.0) + float(e[1])
            r, frames = tl0(meas, s, seed, frames)
            frames.joints = {**frames.joints, **{k: v for k, v in start.items() if "_head_" in k}}
            try:
                frames.depths = [material_holes(r, meas, d, "head_depth", rz.rng) for d in frames.depths]
            except Exception:  # noqa: BLE001
                pass
            return r, frames

        def segmenter(r, meas, camera="head_color"):
            return NoisySegmenter(seg0(r, meas, camera), rz)

        # one draw per look (the 9.3 % is per real look), for the look's own phrase only (not the bin's find)
        fail = rz.rng.random() < rz.p_no_target
        wrong = rz.p_wrong_item > 0 and rz.rng.random() < rz.p_wrong_item

        def find(ov, seg, ph, allow_new=False, vlm=None):
            hits = find0(ov, seg, ph, allow_new=allow_new, vlm=vlm)
            if ph != phrase:
                return hits
            if hits and fail:
                rz.events.append({"kind": "no_target", "phrase": ph})
                return [Hit("", 0.0, "realistic bench: no usable target (the measured 9.3 %)")]
            if hits and wrong:
                others = [o for o in ov.objects if o.label != "bin" and o.oid != hits[0].oid]
                if others:
                    o = others[int(rz.rng.integers(len(others)))]
                    rz.events.append({"kind": "wrong_item", "phrase": ph})
                    return [Hit(o.oid, hits[0].score, "realistic bench: the wrong item")]
            return hits

        with _LOOK_LOCK:
            T.twin_look, T.TwinSegmenter, O.find = twin_look, segmenter, find
            try:
                return self.inner.look(phrase, **kw)
            finally:
                T.twin_look, T.TwinSegmenter, O.find = tl0, seg0, find0


def summarize(res: List[Dict]) -> Dict:
    """Three in a row, items in, false "in the bin", and every asked-for item that didn't go in by reason."""
    three = sum(1 for r in res if r.get("three_asked"))
    asked_in = sum(r.get("asked_in", 0) for r in res)
    false_in = sum(r.get("false_in", 0) for r in res)
    reasons: Dict[str, int] = {}
    for r in res:
        for why in r.get("reasons", []):
            reasons[why] = reasons.get(why, 0) + 1
    return {"runs": len(res), "three_in_a_row": three, "asked_in_bin": asked_in, "asked": 3 * len(res),
            "false_in_bin": false_in, "wrong_items_in_bin": sum(r.get("wrong_in", 0) for r in res), "reasons": reasons,
            **({"orders_right": sum(1 for r in res if r.get("order_right")),
                "talk_s": sorted(r["talk_s"] for r in res if "talk_s" in r)} if any("talk_s" in r for r in res) else {})}


def grade(out: Dict) -> Dict:
    """Per run: which asked-for items went in, which other items went in (the wrong ones), the robot's claims
    ("<obj> in the bin" receipts whose item isn't there), and per missing asked-for item, a reason class."""
    names = out.get("names", {})
    words = out.get("words", [])
    in_bin = set(out.get("in_bin", []))
    by_kind = {k: n for n, k in names.items()}
    asked = {w: by_kind.get(w) for w in words}
    got = [w for w, n in asked.items() if n in in_bin]
    wrong = [n for n in in_bin if names.get(n) not in words]
    ev = out.get("realism", {}).get("events", [])
    claimed = []
    for rc in out.get("receipts", []):
        if rc["tool"] in ("fetch", "discard") and rc["status"] == "done" and "in the bin" in rc["say"]:
            claimed.append(rc["say"])
    # a claim is false when the robot says an asked-for word is in, and that item isn't (or nothing went in)
    false_in = 0
    for d in out.get("drops", []):
        if d.get("where") == "bin":
            w = d.get("word")
            n = by_kind.get(w)
            if n is None or n not in in_bin:
                false_in += 1
    reasons = []
    for w, n in asked.items():
        if n in in_bin:
            continue
        reasons.append(_reason(out, w, ev))
    out_ = {"asked_in": len(got), "three_asked": len(got) == 3, "wrong_in": len(wrong), "false_in": false_in,
            "reasons": reasons, "claims": len(claimed)}
    if out.get("readback"):  # the talk before the first motion: rounds, its time (readback_sim.talk_seconds)
        from roplay.orchestrator.readback_sim import talk_seconds

        dl = out.get("dialogue", [])
        out_.update(order_right=list(out.get("ordered", [])) == list(words), rounds=len([d for d in dl if d["robot"]]),
                    talk_s=talk_seconds(dl))
    return out_


def _reason(out: Dict, w: str, ev: List[Dict]) -> str:
    """The class of why the asked-for item `w` didn't go in: decider (misheard / wrong fetch: it was never asked
    for), perception (the look gave no target), reach/planning, grip (slipped: rehearsal or real), drop (released
    but not in), or not tried. From the last failed fetch of `w` ("fetch <w> stopped at <stage>: <why>")."""
    if "ordered" in out and out.get("readback"):  # the read-back ran: what matters is the order confirmed
        if w not in out.get("ordered", []):
            return "decider"  # misheard and not caught (or the order never confirmed)
    elif any(e["kind"] == "mishear" and e["said"] == w for e in ev):
        return "decider"  # never asked for: the order had another word
    for d in out.get("drops", []):
        if d.get("word") == w and d.get("where") not in ("bin", None):
            return "drop"
    fails = [rc["say"] for rc in out.get("receipts", []) if rc["tool"] == "fetch" and rc["status"] != "done"
             and f"fetch {w} " in rc["say"]]
    if not fails:
        if any(e["kind"] == "decider_wrong" and e["meant"] == w for e in ev):
            return "decider"  # a wrong fetch in its place, and it wasn't fetched after
        return "not tried" if not out.get("error") else "crash"
    say = fails[-1].lower()
    stage = say.split("stopped at ", 1)[1].split(":", 1)[0].strip() if "stopped at " in say else ""
    if "slip" in say:
        return "grip"
    if stage != "look" and any(k in say for k in ("reach", "too close", "plan", "collide", "bump", "path")):
        return "reach/planning"
    if stage == "look" or any(k in say for k in ("can't see", "don't see", "couldn't find", "which one",
                                                    "not sure which", "didn't see", "no usable")):
        return "perception"
    if stage in ("discard", "drop") and any(k in say for k in ("missed the bin", "not in the bin", "outside the bin")):
        return "drop"
    if any(k in say for k in ("reach", "too close", "plan", "collide", "bump", "path", "practis", "practic")):
        return "reach/planning"
    return f"other ({stage or 'unknown'})"


def main(argv: Optional[List[str]] = None) -> int:
    from roplay.orchestrator import three_twin

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", choices=sorted(three_twin.TABLES) + ["both"], default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default=str(ROOT / "results" / "demo1_realistic"))
    ap.add_argument("--head-err", type=float, default=0.0, help="head pose error, rad (1 sigma, pitch and yaw)")
    ap.add_argument("--p-wrong-item", type=float, default=0.0, help="the eyes choose another item (not measured: 0/43)")
    ap.add_argument("--ideal-arm", action="store_true", help="the hardware twin's arm as in three_twin (no dead time)")
    ap.add_argument("--fetches", type=int, default=1)
    ap.add_argument("--scene-only", action="store_true",
                    help="ablation: the realistic scenes, sensors and arm, but no perception or decider errors")
    ap.add_argument("--torso", action="store_true", help="the rehearsals may lean / turn the torso (RealG2 torso on)")
    ap.add_argument("--regrade", action="store_true", help="grade the saved runs in --out again (no bench run)")
    ap.add_argument("--readback", action="store_true",
                    help="the order is read back first and the simulated person answers (docs/research/order_readback.md)")
    ap.add_argument("--p-notice", type=float, default=None, help="the person notices a wrong word in the read-back (0.9)")
    a = ap.parse_args(argv)
    if a.regrade:
        res = []
        for f in sorted(Path(a.out).glob("*_graded.json")):
            out = json.loads(f.read_text())
            out["grade"] = g = grade(out)
            f.write_text(json.dumps(out, indent=1, default=str))
            print(json.dumps({"table": out.get("table"), "seed": out.get("seed"), "words": out.get("words"), **g}))
            res.append(g)
        summ = summarize(res)
        (Path(a.out) / "summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ))
        return 0
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    tables = sorted(three_twin.TABLES) if a.table == "both" else [a.table]
    res = []
    for table in tables:
        for s in a.seeds:
            rz = Realism(head_err_rad=a.head_err, p_wrong_item=a.p_wrong_item, measured_arm=not a.ideal_arm,
                         p_notice=a.p_notice,
                         **(dict(p_no_target=0.0, p_miss_item=0.0, mask_px=0, p_mishear=0.0, p_call_wrong=0.0)
                            if a.scene_only else {}))
            try:
                out = three_twin.run(table, s, "after", Path(a.out), realism=rz, fetches=a.fetches, torso=a.torso,
                                     readback=a.readback)
            except Exception as e:  # noqa: BLE001 -- a crashed run is a failed run, logged
                out = {"table": table, "seed": s, "error": f"{type(e).__name__}: {e}", "in_bin": [], "words": rz._words,
                       "names": {}, "realism": rz.describe()}
            g = grade(out)
            out["grade"] = g
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"{table}_{s}_graded.json").write_text(json.dumps(out, indent=1, default=str))
            print(json.dumps({"table": table, "seed": s, "words": out.get("words"), **g}), flush=True)
            res.append(g)
    summ = summarize(res)
    (Path(a.out) / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
