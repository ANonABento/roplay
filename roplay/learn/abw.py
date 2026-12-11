"""AgiBot World 2026 (real G2 teleop, LeRobot v2.1) helpers: pick segments, item kinds, frames.

Annotations live in each shard's meta/info.json:
- `instruction_segments[ep]`: step labels, e.g. skill "Pick(Pick up)", "Right arm picks up the
  small empty Coke bottle on the table", start / success / end frame;
- `affordance_annotations` (PhysicalReasoning only): per pick segment, a VLM-made bbox and target
  point on top_head at a few frames, plus a 2-D trace of the gripper centre (gripper_offset_m 0.15);
- `key_frame`: task frames with is_result_succeed, error / intervention frames.

Frame conventions (found by roplay-0c, docs/research/world_models.md): in the raw v2.1 shards
`state/end/arm_*` and `action/end/*` are both relative to the arm base; robot-base = arm_base(waist)
@ that. `extrinsic_end_T_head_front_rgbd_aligned/*` (in observation.state) is the head camera's
pose in the robot base frame (GE-Sim uses it as camera-to-world).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import numpy as np

# Our demo-1 item kinds and the words that name them in the instructions. Order matters: the first
# kind whose pattern matches wins ("can" in "trash can" is a place, so destinations are cut first).
KINDS = [
    ("can", r"\bcans?\b|\bcanned\b|\btin\b|soda can|beer can"),
    ("cup", r"\bcups?\b|\bmugs?\b|\bglass(es)?\b|tumbler"),
    ("bottle", r"\bbottles?\b|\bbottled\b|\bjar\b|yogurt drink|\bdrinks?\b"),
    ("cube", r"\bcubes?\b|\bblocks?\b|\bdice\b"),
    ("pipe", r"\bpipes?\b|\btubes?\b|\brods?\b|\bsticks?\b|\bmarker\b|\bpens?\b|\bbrush\b"),
    ("box", r"\bbox(es|ed)?\b|\bcarton\b|\bcase\b|\bpackage\b|\bpack\b"),
    ("bag", r"\bbags?\b|\bbagged\b|\bpouch\b|\bsachet\b|\bwrapper\b|\bchips\b"),
    ("bowl", r"\bbowls?\b|\bplate\b|\bdish\b"),
    ("ball", r"\bball\b|\bapple\b(?! flavou?r)|\bfruit\b|\bsphere\b|yellow orange|\boranges?$"),
    ("cloth", r"\btowel\b|\bcloth\b|\bshirt\b|\bclothes\b|\bsock|\bnapkin\b|\btissue\b"),
]
_KIND_RE = [(k, re.compile(p, re.I)) for k, p in KINDS]
_PICK_RE = re.compile(r"\b(pick|picks|picked|grab|grabs|take|takes|lift|lifts)\b", re.I)
_ARM_RE = re.compile(r"\b(left|right)\s+(arm|hand|gripper)\b", re.I)


def item_phrase(instruction: str) -> str:
    """The thing picked: 'Right arm picks up the small empty Coke bottle on the table' -> 'small
    empty Coke bottle'. Rough (cuts at on / from / in / into / with the ... arm)."""
    s = instruction.strip().rstrip(".")
    m = re.search(r"\b(?:picks?|picked|grabs?|grabbed|takes?|took|lifts?|lifted)\s+(?:up\s+)?(.*)", s, re.I)
    s = m.group(1) if m else s
    s = re.split(r"\s+(?:on|from|in|into|at|off|out of|inside|with the (?:left|right))\s+", s, maxsplit=1)[0]
    s = re.sub(r"^(the|a|an)\s+", "", s.strip(), flags=re.I)
    s = re.sub(r"^(?:(?:the\s+)?(?:left|right)\s+arm\s+)?(?:picked up|picks up)\s+(?:the|a|an)?\s*", "", s, flags=re.I)
    return s


def item_kind(phrase: str) -> str:
    for k, rx in _KIND_RE:
        if rx.search(phrase):
            return k
    return "other"


def arm_of(instruction: str) -> Optional[str]:
    m = _ARM_RE.search(instruction)
    return m.group(1).lower() if m else None


@dataclass
class PickSeg:
    shard: str  # e.g. PhysicalReasoning/opensourcev4-20261001/lerobot/task_87262/01
    task: str
    episode: int
    instruction: str
    item: str
    kind: str
    arm: Optional[str]
    start: int
    end: int
    success_frame: Optional[int]
    bbox: Optional[List[float]] = None  # top_head xyxy normalised, at bbox_frame
    bbox_frame: Optional[int] = None
    extra: Dict = field(default_factory=dict)


def is_pick(seg: Dict) -> bool:
    skill = (seg.get("skill") or "").lower()
    ins = seg.get("instruction") or ""
    if (seg.get("track") or "").lower() == "subtask" or len(ins.split()) < 3:
        return False  # "Pickup." wrappers over a whole subtask; the real steps are on the default track
    if skill.startswith("pick"):
        return True
    return bool(not skill or skill.startswith("other")) and bool(_PICK_RE.search(ins)) and "place" not in ins.lower()


def pick_segments(info: Dict, shard: str = "") -> Iterator[PickSeg]:
    """Every pick step in one shard's info.json, with the affordance bbox when there is one."""
    task = ""
    aff = (info.get("affordance_annotations") or {}).get("episodes", {})
    for ep, segs in (info.get("instruction_segments") or {}).items():
        boxes = {}
        for a in (aff.get(str(ep), {}) or {}).get("segments", []):
            for fr in a.get("frames", []):
                bb = (fr.get("modalities") or {}).get("bbox") or {}
                if bb.get("found") and bb.get("bbox_xyxy_norm"):
                    boxes.setdefault(int(a["start_frame_index"]), (bb["bbox_xyxy_norm"], int(fr["frame_index"])))
                    break
        for s in segs or []:
            if not is_pick(s):
                continue
            ins = s.get("instruction") or ""
            it = item_phrase(ins)
            st = int(s.get("start_frame_index", 0))
            bb = boxes.get(st)
            yield PickSeg(shard=shard, task=task, episode=int(ep), instruction=ins, item=it, kind=item_kind(it),
                          arm=arm_of(ins), start=st, end=int(s.get("end_frame_index", st)),
                          success_frame=s.get("success_frame_index"),
                          bbox=bb[0] if bb else None, bbox_frame=bb[1] if bb else None)


# ---------------------------------------------------------------- state fields and frames

def fields(info: Dict, key: str = "observation.state") -> Dict[str, List[int]]:
    fd = info["features"][key]["field_descriptions"]
    return {k: v.get("indices", list(range(v.get("start", 0), v.get("end", 0)))) for k, v in fd.items()}


def _rot(axis: str, ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    o, z = np.ones_like(ang), np.zeros_like(ang)
    if axis == "x":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def _joint(xyz, axis, ang):
    t = np.tile(np.eye(4), (len(ang), 1, 1))
    t[:, :3, 3] = xyz
    t[:, :3, :3] = _rot(axis, ang)
    return t


def arm_base(waist: np.ndarray) -> np.ndarray:
    """G2 arm-base pose in the robot base frame from the 5 waist joints (GE-Sim's fixed geometry,
    gesim.worldoracle.geometry._g02_body_frames)."""
    body = np.tile(np.eye(4), (len(waist), 1, 1))
    for i, (xyz, axis) in enumerate(zip([(0.102, 0, 0.144), (0, 0, 0.36), (0, 0, 0.38), (0, 0, 0), (0, 0, 0.149)], "yyyxz")):
        body = body @ _joint(xyz, axis, waist[:, i])
    return body @ _joint((0, 0, 0.3085), "x", np.full(len(waist), -np.pi / 2))


def quat_xyzw_to_R(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def hand_poses(state: np.ndarray, f: Dict[str, List[int]]) -> np.ndarray:
    """(T, 2, 4, 4) measured end poses (left, right) in the robot base frame."""
    T = len(state)
    xyz = state[:, f["state/end/arm_position"]].reshape(T, 2, 3)
    q = state[:, f["state/end/arm_orientation"]].reshape(T, 2, 4)
    e = np.tile(np.eye(4), (T, 2, 1, 1))
    e[:, :, :3, 3] = xyz
    e[:, :, :3, :3] = quat_xyzw_to_R(q)
    return arm_base(state[:, f["state/waist/position"]])[:, None] @ e


def head_camera(state: np.ndarray, f: Dict[str, List[int]], tag: str = "head_front_rgbd_aligned") -> np.ndarray:
    """(T, 4, 4) camera-to-robot-base pose of the head RGB-D camera."""
    T = len(state)
    c = np.tile(np.eye(4), (T, 1, 1))
    c[:, :3, :3] = state[:, f[f"extrinsic_end_T_{tag}/rotation_matrix"]].reshape(T, 3, 3)
    c[:, :3, 3] = state[:, f[f"extrinsic_end_T_{tag}/translation_vector"]]
    return c
