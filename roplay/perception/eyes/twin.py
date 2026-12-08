"""The whole loop in the twin, no robot: look -> eyes -> find(phrase) -> rehearse, graded against the
twin's truth. Answers "are the eyes good enough for the arm?" before the arm tries it for real.

Per random table (`random_tabletop(seed)`), one target item, three runs:
  truth   the rehearsal on the twin's true scene (the arm's own pass rate, nothing to do with the eyes);
  belief  the rehearsal on what the eyes measured (`to_tabletop`): what gates a real run today;
  real    the twin as the real world, the arm working from the eyes' item poses and sizes (what the
          real run would do after `belief` passed). The planner still sees the true obstacles here
          (the twin's model), so it grades the target's pose/size error, not missed obstacles.
An eyes failure is: the wrong item chosen, `belief` failing where `truth` passed, or `real` failing
where `truth` passed. Every look is saved (record.py) with its result.

`TwinSegmenter` stands in for SAM 3: masks from MuJoCo's segmentation render of the head colour
camera (exact outlines), text from the item kinds and colours. It tests the plumbing and geometry,
not the model: the real looks with MLX SAM 3 test that.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.perception.eyes.objects import ObjectView, find, look_objects, to_tabletop
from roplay.perception.eyes.scene import HeadFrames, build_scene
from roplay.perception.eyes.segment import Mask, _tight_box

COLOUR_NAMES = {"red": (0.85, 0.1, 0.1), "blue": (0.1, 0.35, 0.8), "yellow": (0.95, 0.8, 0.1),
                "green": (0.1, 0.6, 0.3), "white": (0.95, 0.95, 0.95)}


def colour_name(rgba) -> str:
    return min(COLOUR_NAMES, key=lambda k: sum((a - b) ** 2 for a, b in zip(COLOUR_NAMES[k], rgba[:3])))


class TwinSegmenter:
    """SAM 3's two calls, answered from the twin's segmentation render."""

    def __init__(self, robot, meas, camera: str = "head_color"):
        self.r, self.meas, self.cam = robot, meas, camera

    def encode(self, rgb: np.ndarray) -> Dict:
        import mujoco

        r, m = self.r, self.r.m
        cams = r.cameras  # the model's camera as rendered (lens-widened if it has a lens map)
        w, h = (int(x) for x in m.cam_resolution[m.camera(self.cam).id])
        from roplay.sim import gl

        rd = gl.renderer(m, h, w)
        rd.enable_segmentation_rendering()
        mujoco.mj_camlight(m, r.d)
        rd.update_scene(r.d, camera=self.cam)
        seg = rd.render()
        rd.close()
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        body = np.where(geom >= 0, m.geom_bodyid[np.clip(geom, 0, None)], -1)
        lens = cams._lens.get(self.cam)
        names = {it.name for it in self.meas.items} | {"bin"}
        masks = {}
        for n in names:
            try:
                bid = m.body(n).id
            except KeyError:
                continue
            ids = [bid] + [b for b in range(m.nbody) if m.body_parentid[b] == bid and b != bid]
            mk = np.isin(body, ids)
            if lens is not None:
                mk = lens(mk.astype(np.float32)) > 0.5
            if mk.shape != rgb.shape[:2]:
                continue
            if mk.any():
                masks[n] = mk
        return {"masks": masks, "shape": rgb.shape[:2]}

    def boxes(self, enc: Dict, boxes, points=None) -> List[Mask]:
        out = []
        H, W = enc["shape"]
        for u0, v0, u1, v1 in boxes:
            best, n = None, 0
            for name, mk in enc["masks"].items():
                k = int(mk[max(0, v0):v1 + 1, max(0, u0):u1 + 1].sum())
                if k > n:
                    best, n = name, k
            if best is None or n < 20:
                out.append(Mask(np.zeros((H, W), bool), 0.0, (0, 0, 0, 0)))
            else:
                mk = enc["masks"][best]
                out.append(Mask(mk.copy(), 0.95, _tight_box(mk)))
        return out

    def text(self, enc: Dict, phrase: str, threshold: float = 0.3) -> List[Mask]:
        words = set(phrase.lower().split())
        out = []
        for it in self.meas.items:
            if it.name not in enc["masks"]:
                continue
            kind = set(it.kind.split())
            colour = colour_name(it.rgba)
            said_colours = words & set(COLOUR_NAMES)
            if kind <= words or (kind & words and len(kind) > 1):
                if said_colours and colour not in said_colours:
                    continue
                out.append(Mask(enc["masks"][it.name], 0.9, _tight_box(enc["masks"][it.name]), phrase))
        if words & {"bin", "container", "box"} and "bin" in enc["masks"]:
            out.append(Mask(enc["masks"]["bin"], 0.85, _tight_box(enc["masks"]["bin"]), phrase))
        return out


LOOK_HEAD_PITCH = 0.45  # rad, idx13_head_joint3 (+ = down). The snapshot's 0.346 puts the table's near edge
#                         on the image's last rows: unseen on 4 of 6 random tables; 0.45 sees it on all
#                         six (within 2 mm) and still sees 1.7 m out.


def look_pose(snapshot: Optional[Path] = None, head_pitch: Optional[float] = LOOK_HEAD_PITCH) -> Dict[str, float]:
    """The real torso from a snapshot, head tipped to `head_pitch`, arms tucked (hands out of the work area)."""
    from roplay.sim.view import TRAVEL

    snapshot = snapshot or Path(__file__).resolve().parents[3] / "data" / "robot" / "snap_1130" / "pose_tf.json"
    joints = json.loads(Path(snapshot).read_text())["joints"]
    start = {k: v for k, v in joints.items() if "_body_" in k or "_head_" in k}
    start.update({k: v for k, v in TRAVEL.items() if "_arm_" in k})
    if head_pitch is not None:
        start["idx13_head_joint3"] = head_pitch
    return start


def twin_look(meas, start: Dict[str, float], seed: int = 0):
    """The twin's head frames of `meas` from `start` (sensor noise on), and the robot (for the segmenter)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(meas, seed), start_joints=start, sensor_noise=True)
    c, d = r.camera_frame("head_color"), r.camera_frame("head_depth")
    names = list(r.profile.joints)
    allj = dict(zip(names, r.joint_positions(names), strict=True))
    return r, HeadFrames(c.image, [d.image], allj, f"twin_{seed}", twin=True)


def belief_objects(tm, place: str, stamp: float = 0.0, names: Optional[Dict[str, str]] = None):
    """PerceivedObjects from a TabletopMeas, as `perceive` would report them (ids renamed by `names`)."""
    from roplay.storage.schemas import PerceivedObject

    out = []
    h = tm.table.height
    for it in tm.items:
        if it.shape == "cylinder":
            ext, z, yaw = (2 * it.dims[0], 2 * it.dims[0], it.dims[1]), h + it.dims[1] / 2, 0.0
        else:
            ext, z, yaw = tuple(it.dims), h + it.dims[2] / 2, it.yaw
        out.append(PerceivedObject(object_id=(names or {}).get(it.name, it.name), label=it.kind, station=place,
                                   pose=(it.x, it.y, z, yaw), extents=ext, shape=it.shape, confidence=1.0,
                                   roundness=tuple(it.roundness) if it.shape == "superquadric" else None,
                                   stamp=stamp, source="camera"))
    return out


def run_on_truth(meas, tm, target: str, names: Dict[str, str], start: Dict[str, float], arms=None) -> Dict:
    """The twin as the real world (`meas`), the skills working from the eyes' scene (`tm`), like the real
    run after a passing rehearsal. `names`: eyes id -> true item name (contacts with the target are ok)."""
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False)
    hits: set = set()

    def watch(_t):
        for b in r.bumps():
            part, thing = b.split("|")
            if thing == target and part.startswith("gripper_"):
                continue
            hits.add(b)

    r.reflex = watch

    class EyesSkills(SimSkills):
        def perceive(self, place):
            return [o for o in belief_objects(tm, place, self.r.now(), names)
                    if not (self.held and o.object_id == self.held.item)]

    sk = EyesSkills(r, stationary=True, allow_torso=False, arms=arms)
    arm_names = [j for a in r.profile.arms.values() for j in a.joints]
    home = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    out = run_pick_place(r, sk, target, home)
    if out.get("ok"):  # the twin knows: did the item really end up in the bin?
        p = r.d.body(target).xpos
        b = meas.bin
        inside = abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2]
        if not inside:
            out.update(ok=False, why=f"{target} not in the bin (at {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
    out["hits"] = sorted(hits)
    if hits:
        out["ok"] = False
        out["why"] = f"touched {', '.join(sorted(hits))}" + ("" if out.get("why") in (None, "done") else f"; {out['why']}")
    return out


@dataclass
class Trial:
    seed: int
    target: str  # true item name
    phrase: str
    chosen: Optional[str]  # eyes id
    chosen_is_target: bool
    ask: bool  # several hits: the robot would ask
    bin_seen: bool  # the eyes found the bin where it is
    bin_on_table: bool  # False: on the floor beside the table, mostly below the view (needs a head turn)
    occluded: bool  # the chosen item is partly hidden behind a nearer one (its size is a lower bound)
    pos_err: Optional[float]  # m, chosen centre vs truth
    size_err: Optional[List[float]]  # m, chosen size - true size (x/y/z or diameter/height)
    truth: Dict
    belief: Optional[Dict]
    real: Optional[Dict]
    look_dir: Optional[str]
    secs: float
    physics: Optional[Dict] = None  # physics_cover: did the chosen item's prior band cover the twin's truth

    @property
    def eyes_ok(self) -> bool:
        if not self.chosen_is_target or self.ask:
            return False
        if not self.bin_seen:
            return not self.bin_on_table  # a floor bin below the view: not this look's to find (head turn: todo)
        if not self.truth.get("ok"):
            return True  # the arm can't do this one anyway: not the eyes' fault
        if self.home_flake:
            return True
        return bool(self.belief and self.belief.get("ok") and self.real and self.real.get("ok"))

    @property
    def home_flake(self) -> bool:
        """Picked and dropped from the eyes' scene, then only the move home failed (it lands on another
        arm shape over mm differences): the arm's, not the eyes'."""
        r = self.belief or {}
        return (not r.get("ok") and r.get("why") == "couldn't get back to the start pose"
                and (r.get("pick") or {}).get("status") == "done" and (r.get("drop") or {}).get("status") == "done")


COVER_SIGMA = 2.0  # a prior "covers" the truth when it is within this many std of its mean


def physics_cover(belief, truth_mass: Optional[float], truth_friction: Optional[float], k: float = COVER_SIGMA) -> Dict:
    """How the eyes' prior for one item (an ItemMeas with mass/friction and their std) did against the
    true values: z-scores and whether each is inside +-k std. A band of 0 covers only an exact value."""
    out = {"source": belief.physics_source, "note": belief.physics_note}
    for q, truth, mean, std in (("mass", truth_mass, belief.mass, belief.mass_std),
                                ("friction", truth_friction, belief.friction, belief.friction_std)):
        if truth is None:
            continue
        z = (truth - mean) / std if std else (0.0 if abs(truth - mean) < 1e-9 else math.inf)
        out.update({q: round(mean, 4), f"{q}_std": std, f"{q}_truth": round(float(truth), 4),
                    f"{q}_z": round(z, 2) if math.isfinite(z) else None, f"{q}_ok": bool(abs(z) <= k)})
    out["ok"] = all(out[f"{q}_ok"] for q in ("mass", "friction") if f"{q}_ok" in out)
    return out


def score_priors_on_props(props: Optional[Dict] = None, k: float = COVER_SIGMA) -> List[Dict]:
    """The props answer key (configs/venues/props.yaml + the pick skills' priors) scoring the eyes'
    priors (the object library, configs/library/objects/): each prop with a known mass, named as a person would ("drink
    can", each brand), through the same tiers the robot uses. Eval only: robot code never reads props."""
    from roplay.perception.eyes.physics import item_physics
    from roplay.sim.scene import load_props
    from roplay.sim.tabletop import ItemMeas

    props = load_props() if props is None else props
    skills_dir = Path(__file__).resolve().parents[3] / "configs" / "skills"
    rows = []
    for kind, p in props.items():
        sk = skills_dir / f"pick_{kind}.json"
        oa = json.loads(sk.read_text())["object_abstraction"] if sk.exists() else {}
        pp = oa.get("physical_priors") or {}
        mass = p.get("mass_kg") or pp.get("estimated_mass_kg")
        if mass is None:
            continue  # the shelf, ...: nothing to score
        dm = oa.get("dimensions_m") or {}
        if p.get("dims"):
            dims = list(p["dims"])
            shape = "cylinder" if len(dims) == 2 else "box"
        elif oa.get("primitive_type") == "cylinder":
            shape, dims = "cylinder", [dm["radius"], dm["height"]]
        elif dm:
            shape, dims = "box", [dm["x"], dm["y"], dm["z"]]
        else:
            continue
        shape = "box" if shape not in ("cylinder", "box") else shape
        for name in [kind.replace("_", " "), *(p.get("brands") or {})]:
            ph = item_physics([name], {}, shape, dims)
            b = ItemMeas(name=kind, kind=kind, shape=shape, dims=dims, x=0, y=0, mass=ph.mass, friction=ph.friction,
                         mass_std=ph.mass_std, friction_std=ph.friction_std, physics_source=ph.source, physics_note=ph.note)
            rows.append({"prop": kind, "name": name, **physics_cover(b, float(mass), pp.get("friction_coeff"), k)})
    return rows


def _brief(out: Optional[Dict]) -> Optional[Dict]:
    if out is None:
        return None
    return {k: out.get(k) for k in ("ok", "why", "hits", "t_sim_s")} | \
        {k: {"status": out[k]["status"], "say": out[k]["say"]} for k in ("pick", "drop") if k in out}


def ready_pose(snapshot: Optional[Path] = None) -> Dict[str, float]:
    """Where the arm session starts its picks (pick_place's snapshot: arms forward, ready)."""
    snapshot = snapshot or Path(__file__).resolve().parents[3] / "data" / "robot" / "snap_1130" / "pose_tf.json"
    j = json.loads(Path(snapshot).read_text())["joints"]
    return {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def demo_tabletop(seed: int, n_items=(1, 4)):
    """Random tables laid out like the real demo (data/robot/a1/live*/scene.yaml): table edge 0.44-0.52 m
    out, items 0.68-0.88 m out within 15 cm of the centre line, the bin on the table off to one side."""
    from roplay.sim.tabletop import KINDS, BinMeas, ItemMeas, TableMeas, TabletopMeas, _radius, COLORS

    rng = np.random.default_rng(10_000 + seed)
    t = TableMeas(near_x=float(rng.uniform(0.44, 0.52)), height=float(rng.uniform(0.72, 0.80)), depth=0.8, length=1.6,
                  y=float(rng.uniform(-0.05, 0.05)))
    side = -1.0 if rng.random() < 0.7 else 1.0  # mostly on the right, like the real bin
    b = BinMeas(x=float(rng.uniform(0.95, 1.1)), y=float(side * rng.uniform(0.30, 0.40)),
                size=(float(rng.uniform(0.30, 0.38)), float(rng.uniform(0.22, 0.27)), float(rng.uniform(0.09, 0.13))),
                z=t.height)
    items, counts = [], {}
    want = int(rng.integers(n_items[0], n_items[1] + 1))
    for _ in range(300):
        if len(items) >= want:
            break
        kind = list(KINDS)[int(rng.integers(len(KINDS)))]
        shape, dims, mass = KINDS[kind]
        dims = [float(d * rng.uniform(0.92, 1.08)) for d in dims]
        r = dims[0] if shape == "cylinder" else 0.5 * math.hypot(dims[0], dims[1])
        x, y = float(rng.uniform(0.68, 0.88)), float(rng.uniform(-0.15, 0.15))
        if any(math.hypot(x - o.x, y - o.y) < r + _radius(o) + 0.07 for o in items):
            continue
        n = counts.get(kind, 0)
        counts[kind] = n + 1
        items.append(ItemMeas(name=f"{kind.replace(' ', '_')}_{n}", kind=kind, shape=shape, dims=dims, x=x, y=y,
                              yaw=float(rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0, mass=mass,
                              rgba=COLORS[int(rng.integers(len(COLORS)))]))
    return TabletopMeas(table=t, bin=b, items=items)


def trial(seed: int, target_index: int = 0, arms: Sequence[str] = ("right",), save_root: Optional[Path] = None,
          skip_truth: bool = False, start_from: str = "ready", tables: str = "demo", meas=None, tag: str = "") -> Trial:
    """tables: "demo" (demo_tabletop: the real layout), "random" (random_tabletop: anything goes), or
    pass `meas` (a scene file's TabletopMeas, e.g. the arm session's live*/scene.yaml).
    start_from: "ready" (look with the arms tucked, pick from pick_place's ready pose) or "look"."""
    from roplay.perception.eyes.record import add_result, save_look
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import random_tabletop

    t0 = time.time()
    if meas is None:
        meas = demo_tabletop(seed) if tables == "demo" else random_tabletop(seed)
    look = look_pose()
    start = ready_pose() if start_from == "ready" else look
    it = meas.items[target_index % len(meas.items)]
    phrase = f"the {colour_name(it.rgba)} {it.kind}"
    arms = list(arms)
    r, frames = twin_look(meas, look, seed)
    view = build_scene(frames)  # the twin renders the head depth registered to colour, as the robot's arrives
    seg = TwinSegmenter(r, meas)
    ov: ObjectView = look_objects(view, seg)
    hits = find(ov, seg, phrase)
    chosen = ov.get(hits[0].oid) if hits and hits[0].oid else None

    # which true item each seen object is (nearest centre within 5 cm)
    names: Dict[str, str] = {}
    for o in ov.objects:
        if o.label == "bin":
            continue
        d = [(math.hypot(o.pose[0] - t.x, o.pose[1] - t.y), t.name) for t in meas.items]
        if d and min(d)[0] < 0.05:
            names[o.oid] = min(d)[1]
    is_target = chosen is not None and names.get(chosen.oid) == it.name
    b = ov.bin
    bin_seen = b is not None and math.hypot(b.pose[0] - meas.bin.x, b.pose[1] - meas.bin.y) < 0.05
    pos_err = size_err = None
    if chosen is not None:
        pos_err = math.hypot(chosen.pose[0] - it.x, chosen.pose[1] - it.y)
        if it.shape == "cylinder":
            size_err = [chosen.extents[0] - 2 * it.dims[0], chosen.extents[2] - it.dims[1]]
        else:
            size_err = [a - b for a, b in zip(sorted(chosen.extents[:2]), sorted(it.dims[:2]))] + [chosen.extents[2] - it.dims[2]]

    truth = rehearse(meas, it.name, start, arms=arms) if not skip_truth else {"ok": None}
    belief = real = phys = None
    if is_target:
        chosen.label = it.kind  # the phrase named it
        tm = to_tabletop(ov)
        b = next((i for i in tm.items if i.name == chosen.oid), None)
        phys = physics_cover(b, it.mass, it.friction) if b is not None else None
    if is_target and bin_seen:
        belief = rehearse(tm, chosen.oid, start, arms=arms)
        if belief.get("ok"):
            real = run_on_truth(meas, tm, it.name, names, start, arms=arms)

    look_dir = None
    if save_root is not None:
        d = save_look(ov, save_root, tag=tag or f"twin{seed}", phrase=phrase, hits=hits, chosen=chosen.oid if chosen else None,
                      meta={"twin_seed": seed, "tables": tables if not tag else tag, "target": it.name, "truth_scene": meas.model_dump(), "names": names})
        add_result(d, chosen_is_target=is_target, bin_seen=bin_seen, pos_err=pos_err, size_err=size_err, truth=_brief(truth),
                   belief=_brief(belief), real=_brief(real), physics=phys)
        look_dir = str(d)
    return Trial(seed, it.name, phrase, chosen.oid if chosen else None, is_target, len(hits) > 1, bin_seen,
                 meas.bin.z > 0, bool(chosen is not None and chosen.occluded_by), pos_err, size_err,
                 _brief(truth), _brief(belief), _brief(real), look_dir, round(time.time() - t0, 1), phys)
