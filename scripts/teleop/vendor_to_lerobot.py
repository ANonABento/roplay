"""Vendor teleop episodes (vendor_teleop_record.py) -> labelled attempts -> our LeRobot v2.1 dataset.

    python scripts/teleop/vendor_to_lerobot.py ~/roplay_data/teleop_vendor/session_1214 \
        --labels ~/roplay_data/teleop_vendor/session_1214/labels.json \
        --out ~/roplay_data/teleop_vendor/session_1214_lerobot [--fps 30] [--parquet stage]
    python scripts/teleop/vendor_to_lerobot.py SESSION --attempts      # print the attempts + joint measures (JSON)

Input, one folder per vendor takeover ("piece"):
    ep_NNN_HHMMSS/joints.npz   t_ns, names (22: waist idx01-05, head idx11-13, arms idx21-27 / idx61-67),
                               position / velocity / effort at 50 Hz, grip_{left,right}_{position,effort}
                               (OmniPicker: -0.785 open .. 0.0 fully closed; width = -angle x 0.150 m)
    ep_NNN_HHMMSS/cams/{head_color,hand_left_color,hand_right_color}/<t_ns>.jpg   10 Hz, 640 wide
    ep_NNN_HHMMSS/meta.json    start_ns, end_ns, end_line (the vendor log line that closed the takeover)

Pieces -> attempts. The vendor cuts its takeover on a "VR jump detected" (pose delta over 0.15 m) or a "VR raw
hard-error" and hands control back 1.5-3.5 s later without the operator doing anything, so such a cut does not end
an attempt: a piece whose end_line is a jump / hard-error cut and whose next piece starts within JOIN_WITHIN_S is
joined to it. "enable_takeover -> false: reset in progress" (the vendor reset sends the arm home) and the
recorder's STOP file close an attempt. An attempt's clock is the robot's, in seconds from its first joint row;
the gaps between its pieces stay in that clock (labels' spans are on it) and are skipped when frames are made.

Attempts -> dataset. Only the task labels (success, slip, crush) are converted, each over its labelled span:
    observation.state  (21) measured, AgiBot World G2 layout (roplay/learn/abw.py, episodes/adapter.py):
                       left arm idx21-27, right arm idx61-67, grippers (0 open .. 1 closed), waist idx01-05
    action             (21) = observation.state of the NEXT frame (the last frame repeats itself). The vendor
                       recording has no commanded targets, only measured state; our intake's contract is
                       action[k] = commanded[k + 1], so the next measured state stands in for the command.
    images             nearest camera frame (10 Hz cameras, so at 30 fps each frame shows ~3 times), squashed
                       to --image-size (192x320 default, RLDX-1.1's size)
The vendor's arm motion is NOT retimed: it runs well over our 0.3 rad/s cap; each episode's peak joint speed is in
its metadata (our teleop intake would reject these episodes on speed; this converter does not run that check).
The label and the attempt's details are per-episode fields in meta/episodes.jsonl and meta/roplay_source.json.

The 21-d vector is built from the robot's joint names directly (no robot profile needed); the mapping is the one
episodes/adapter.py's G2Adapter makes from the G2 profile. Writing reuses episodes/dataset.EpisodeWriter
(roplay_episodes/1, a temporary folder) and episodes/lerobot21.convert (LeRobot v2.1 + modality.json).
Parquet needs pyarrow (not in the Mac venv): --parquet stage writes npz tables and finish_parquet completes them.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OPEN_RAD, CLOSED_RAD = -0.785, 0.0  # OmniPicker driver reading: open .. fully closed
M_PER_RAD = 0.150  # reading width = -angle x 0.150 m (roplay/runtime/g2/g2math.py)
CAP_RAD_S = 0.3  # our arm joint speed cap
JOIN_WITHIN_S = 5.0
ARM_L = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
ARM_R = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
WAIST = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
NAMES21 = ([f"{s}_arm_j{i}" for s in ("left", "right") for i in range(1, 8)] + ["left_gripper", "right_gripper"]
           + [f"waist_{i}" for i in range(5)])  # = episodes/adapter.G2_NAMES
CAMS = {"head_color": "observation.images.head", "hand_left_color": "observation.images.wrist_left",
        "hand_right_color": "observation.images.wrist_right"}
LABELS = ("success", "slip", "crush", "idle", "setup", "short", "thrash")
TASK_LABELS = ("success", "slip", "crush")
TASK = "Pick up the {item} from the table and put it into the grey bin."
# a grasp: the right gripper closed past open by GRASP_MIN_RAD (~15 mm) for at least GRASP_MIN_S with its MEDIAN
# effort over GRASP_EFFORT (fingers pushing on something; the effort reading flickers sample to sample, so a
# per-sample threshold breaks a real grasp into pieces). The empty hand reads 0-3 (also when parked half closed), a
# full close ~22 whether on an item or on nothing.
GRASP_MIN_RAD, GRASP_EFFORT, GRASP_MIN_S = 0.10, 3.0, 0.3
MOVING_RAD_S = 0.05  # right arm joint speed that counts as motion (motion_span)


def end_kind(meta: Mapping[str, Any]) -> str:
    """How a piece ended: reset (vendor reset, arm home), jump / hard (vendor cut, control comes back), stop."""
    line = str(meta.get("end_line") or "")
    if "reset in progress" in line:
        return "reset"
    if "VR jump" in line:
        return "jump"
    if "hard-error" in line:
        return "hard"
    if "STOP" in str(meta.get("ended_by") or ""):
        return "stop"
    return "other"


@dataclass
class Piece:
    name: str
    root: Path
    meta: Dict[str, Any]
    t_ns: np.ndarray  # (N,) int64 robot clock
    names: List[str]
    position: np.ndarray  # (N, J)
    grip: Dict[str, np.ndarray]  # grip_{left,right}_{position,effort} -> (N,)

    @property
    def end(self) -> str:
        return end_kind(self.meta)

    @property
    def number(self) -> int:
        return int(self.name.split("_")[1])

    def frames(self, cam: str) -> Tuple[np.ndarray, List[Path]]:
        fs = sorted((self.root / "cams" / cam).glob("*.jpg"), key=lambda p: int(p.stem))
        return np.array([int(p.stem) for p in fs], np.int64), fs


def load_piece(root: str | Path) -> Piece:
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    with np.load(root / "joints.npz") as z:
        return Piece(name=root.name, root=root, meta=meta, t_ns=z["t_ns"].astype(np.int64),
                     names=[str(n) for n in z["names"]], position=z["position"].astype(np.float64),
                     grip={k: z[k].astype(np.float64) for k in z.files if k.startswith("grip_")})


def find_pieces(session: str | Path) -> List[Path]:
    return sorted(p for p in Path(session).expanduser().glob("ep_*") if (p / "joints.npz").is_file())


@dataclass
class Attempt:
    """One or more pieces joined across vendor jump / hard-error cuts (module doc)."""

    index: int  # 1-based, in session order
    pieces: List[Piece]
    gaps_s: List[float] = field(default_factory=list)  # between consecutive pieces (last row -> next first row)

    @property
    def name(self) -> str:
        return f"A{self.index:02d}"

    @property
    def episodes(self) -> List[str]:
        return [p.name for p in self.pieces]

    @property
    def t0_ns(self) -> int:
        return int(self.pieces[0].t_ns[0])

    def joined(self) -> Dict[str, Any]:
        """The pieces' arrays end to end on the attempt clock (s from the first row); `piece` = source piece."""
        names = self.pieces[0].names
        for p in self.pieces[1:]:
            if p.names != names:
                raise ValueError(f"{p.name}: joint names differ from {self.pieces[0].name}")
        return {"t": np.concatenate([(p.t_ns - self.t0_ns) / 1e9 for p in self.pieces]), "names": names,
                "position": np.concatenate([p.position for p in self.pieces]),
                "piece": np.concatenate([np.full(len(p.t_ns), k) for k, p in enumerate(self.pieces)]),
                **{k: np.concatenate([p.grip[k] for p in self.pieces]) for k in self.pieces[0].grip}}

    def windows(self) -> List[Tuple[float, float]]:
        """Each piece's [first, last] joint row on the attempt clock: where data exists."""
        return [((p.t_ns[0] - self.t0_ns) / 1e9, (p.t_ns[-1] - self.t0_ns) / 1e9) for p in self.pieces]

    def frames(self, cam: str) -> Tuple[np.ndarray, List[Path]]:
        ts, fs = [], []
        for p in self.pieces:
            t, f = p.frames(cam)
            ts.append((t - self.t0_ns) / 1e9)
            fs += f
        return (np.concatenate(ts) if ts else np.zeros(0)), fs

    @property
    def seconds(self) -> float:
        w = self.windows()
        return float(w[-1][1] - w[0][0])


def group_attempts(pieces: Sequence[Piece], join_within_s: float = JOIN_WITHIN_S) -> List[Attempt]:
    """Join a piece cut by a vendor jump / hard error to the next one when that starts within join_within_s."""
    out: List[Attempt] = []
    cur: Optional[Attempt] = None
    for p in sorted(pieces, key=lambda q: int(q.t_ns[0])):
        if cur is not None:
            last = cur.pieces[-1]
            gap = (int(p.t_ns[0]) - int(last.t_ns[-1])) / 1e9
            if last.end in ("jump", "hard") and gap <= join_within_s:
                cur.pieces.append(p)
                cur.gaps_s.append(round(gap, 2))
                continue
        cur = Attempt(index=len(out) + 1, pieces=[p])
        out.append(cur)
    return out


# --- measures from the joints ---------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def grasp(t: np.ndarray, pos: np.ndarray, eff: np.ndarray, min_s: float = GRASP_MIN_S) -> Optional[Dict[str, Any]]:
    """The longest grasp (GRASP_* above) of one gripper: when, how wide (mm, median), how hard (effort median),
    and the narrowest it got (0 mm = a full close: crushed, squeezed out, or closed on nothing)."""
    on = pos - OPEN_RAD > GRASP_MIN_RAD
    best = None
    for i, j in _runs(on):
        if t[j] - t[i] < min_s or np.median(eff[i:j + 1]) < GRASP_EFFORT:
            continue
        if best is None or t[j] - t[i] > t[best[1]] - t[best[0]]:
            best = (i, j)
    if best is None:
        return None
    s = slice(best[0], best[1] + 1)
    return {"from_s": round(float(t[best[0]]), 2), "to_s": round(float(t[best[1]]), 2),
            "hold_s": round(float(t[best[1]] - t[best[0]]), 2),
            "width_mm": round(float(max(0.0, -np.median(pos[s])) * M_PER_RAD * 1e3), 1),
            "effort_median": round(float(np.median(eff[s])), 2),
            "effort_max": round(float(eff[s].max()), 2),
            "min_width_mm": round(float(max(0.0, -pos[s].max()) * M_PER_RAD * 1e3), 1)}


def motion_span(a: "Attempt", pad_s: float = 0.5) -> Optional[Tuple[float, float]]:
    """[first, last] right-arm motion (> MOVING_RAD_S) in the last piece that moves, padded and clipped to the
    piece: a proposal for a task attempt's useful span (pieces before it were the arm standing still)."""
    j = a.joined()
    r = [j["names"].index(n) for n in ARM_R]
    for k in range(len(a.pieces) - 1, -1, -1):
        rows = np.flatnonzero(j["piece"] == k)
        t = j["t"][rows]
        if len(t) < 2:
            continue
        qd = np.abs(np.diff(j["position"][rows][:, r], axis=0)).max(1) / np.maximum(np.diff(t), 1e-3)
        mv = np.flatnonzero(qd > MOVING_RAD_S)
        if len(mv):
            return (round(float(max(t[0], t[mv[0]] - pad_s)), 2), round(float(min(t[-1], t[mv[-1] + 1] + pad_s)), 2))
    return None


def peak_speeds(j: Mapping[str, Any], span: Optional[Tuple[float, float]] = None) -> Dict[str, float]:
    """Peak joint speed (rad/s) of each arm and the waist, and the seconds the right arm spent over our cap.
    Differences are taken inside a piece only (never across a gap)."""
    t, pos, piece = j["t"], j["position"], j["piece"]
    keep = np.ones(len(t), bool) if span is None else (t >= span[0]) & (t <= span[1])
    pair = keep[1:] & keep[:-1] & (piece[1:] == piece[:-1])
    dt = np.maximum(np.diff(t), 1e-3)
    out = {}
    for key, names in (("right_arm", ARM_R), ("left_arm", ARM_L), ("waist", WAIST)):
        cols = [j["names"].index(n) for n in names]
        qd = np.abs(np.diff(pos[:, cols], axis=0)) / dt[:, None]
        qd = qd[pair]
        out[f"peak_{key}_rad_s"] = round(float(qd.max()), 3) if len(qd) else 0.0
        if key == "right_arm":
            out["right_arm_over_cap_s"] = round(float((qd.max(1) > CAP_RAD_S).sum() * np.median(dt)), 2) if len(qd) else 0.0
    return out


def measures(a: Attempt, span: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    j = a.joined()
    t = j["t"]
    keep = np.ones(len(t), bool) if span is None else (t >= span[0]) & (t <= span[1])
    g = grasp(t[keep], j["grip_right_position"][keep], j["grip_right_effort"][keep])
    r = [j["names"].index(n) for n in ARM_R]
    return {"grasp": g, **peak_speeds(j, span),
            "right_arm_range_rad": round(float(np.ptp(j["position"][:, r], 0).max()), 3),
            "grip_right_closest_mm": round(float(-j["grip_right_position"].max() * M_PER_RAD * 1e3), 1),
            "grip_right_effort_max": round(float(np.nanmax(j["grip_right_effort"])), 2)}


def describe(a: Attempt) -> Dict[str, Any]:
    return {"attempt": a.name, "episodes": a.episodes, "gaps_s": a.gaps_s,
            "ends": [p.end for p in a.pieces], "seconds": round(a.seconds, 2),
            "piece_windows_s": [[round(x, 2), round(y, 2)] for x, y in a.windows()],
            "motion_span_s": motion_span(a), **measures(a)}


# --- labels -------------------------------------------------------------------------------------------------
def load_labels(path: str | Path) -> List[Dict[str, Any]]:
    """labels.json -> its attempt entries, checked: a known label, episodes listed, and a span on task labels."""
    raw = json.loads(Path(path).expanduser().read_text())
    rows = raw["attempts"] if isinstance(raw, Mapping) else raw
    seen = set()
    for r in rows:
        name = r.get("attempt")
        if r.get("label") not in LABELS:
            raise ValueError(f"{name}: label {r.get('label')!r}, one of {LABELS}")
        if not r.get("episodes"):
            raise ValueError(f"{name}: no source episodes")
        for e in r["episodes"]:
            if e in seen:
                raise ValueError(f"{name}: episode {e} is in two attempts")
            seen.add(e)
        if r["label"] in TASK_LABELS:
            sp = r.get("span_s")
            if not (isinstance(sp, (list, tuple)) and len(sp) == 2 and float(sp[0]) < float(sp[1])):
                raise ValueError(f"{name}: a {r['label']} attempt needs span_s [t_start, t_end], got {sp!r}")
            if not r.get("item"):
                raise ValueError(f"{name}: a {r['label']} attempt needs its item")
    return list(rows)


# --- conversion -----------------------------------------------------------------------------------------------
def to_vectors(names: Sequence[str], position: np.ndarray, grip_left: np.ndarray, grip_right: np.ndarray) -> np.ndarray:
    """(K, J) joints by the robot's names + the two gripper readings -> (K, 21) G2 vectors (adapter.py layout)."""
    col = {n: i for i, n in enumerate(names)}
    out = np.empty((len(position), 21), np.float32)
    out[:, 0:14] = position[:, [col[n] for n in ARM_L + ARM_R]]
    for k, g in enumerate((grip_left, grip_right)):
        out[:, 14 + k] = np.clip((g - OPEN_RAD) / (CLOSED_RAD - OPEN_RAD), 0.0, 1.0)
    out[:, 16:21] = position[:, [col[n] for n in WAIST]]
    return out


def frame_times(a: Attempt, span: Tuple[float, float], fps: float) -> np.ndarray:
    """The training clock over the span, gaps between pieces skipped: frames where a piece has data, 1 / fps apart."""
    t, out = float(span[0]), []
    wins = a.windows()
    while t <= span[1] + 1e-9:
        inside = [w for w in wins if w[0] - 1e-9 <= t <= w[1] + 1e-9]
        if inside:
            out.append(t)
            t += 1.0 / fps
        else:  # in a gap: go on from the next piece's first row
            nxt = [w[0] for w in wins if w[0] > t]
            if not nxt:
                break
            t = nxt[0]
    return np.asarray(out, np.float64)


def _interp(t: np.ndarray, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    x = x if x.ndim == 2 else x[:, None]
    return np.stack([np.interp(at, t, x[:, j]) for j in range(x.shape[1])], axis=1)


def nearest(ct: np.ndarray, tk: np.ndarray) -> np.ndarray:
    right = np.clip(np.searchsorted(ct, tk), 1, len(ct) - 1)
    return np.where(np.abs(ct[right] - tk) < np.abs(ct[right - 1] - tk), right, right - 1)


def attempt_arrays(a: Attempt, span: Tuple[float, float], fps: float, image_size: Tuple[int, int] = (192, 320),
                   image_fit: str = "squash", cameras: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """One attempt's span on the training clock: (arrays as EpisodeWriter.add takes them, measures)."""
    import cv2

    from roplay.factory.episodes.recorder import fit_image

    j = a.joined()
    tk = frame_times(a, span, fps)
    if len(tk) < 2:
        raise ValueError(f"{a.name}: span {span} holds {len(tk)} frames")
    T = len(tk)
    # piece-wise interpolation (never across a gap: a frame takes its own piece's rows)
    pos = np.empty((T, len(j["names"])))
    gl, gr = np.empty(T), np.empty(T)
    for k, (w0, w1) in enumerate(a.windows()):
        sel = (tk >= w0 - 1e-9) & (tk <= w1 + 1e-9)
        rows = j["piece"] == k
        if sel.any():
            pos[sel] = _interp(j["t"][rows], j["position"][rows], tk[sel])
            gl[sel] = np.interp(tk[sel], j["t"][rows], j["grip_left_position"][rows])
            gr[sel] = np.interp(tk[sel], j["t"][rows], j["grip_right_position"][rows])
    state = to_vectors(j["names"], pos, gl, gr)
    action = np.concatenate([state[1:], state[-1:]], 0)
    head = [j["names"].index(n) for n in j["names"] if "head_joint" in n]
    arrays: Dict[str, Any] = {
        "timestamp": (np.arange(T) / fps).astype(np.float32), "frame_index": np.arange(T, dtype=np.int64),
        "observation.state": state, "action": action,
        "observation.head_joints": pos[:, head].astype(np.float32),
        "observation.gripper_effort": np.stack([np.interp(tk, j["t"], j["grip_left_effort"]),
                                                np.interp(tk, j["t"], j["grip_right_effort"])], 1).astype(np.float32),
        "privileged.item_pose": np.full((T, 7), np.nan, np.float32),
        "stage_index": np.zeros(T, np.int16), "stage_names": [""]}
    skew = {}
    if cameras:
        for cam, key in CAMS.items():
            ct, fs = a.frames(cam)
            if len(ct) < 2:
                raise ValueError(f"{a.name}: {cam} has {len(ct)} frames")
            picks = nearest(ct, tk)
            skew[cam] = round(float(np.abs(ct[picks] - tk).max()), 3)
            cache: Dict[int, np.ndarray] = {}
            for i in np.unique(picks):  # one decode per used frame, shrunk at once
                im = cv2.cvtColor(cv2.imread(str(fs[i])), cv2.COLOR_BGR2RGB)
                cache[int(i)] = fit_image(im, image_size, image_fit)
            arrays[key] = np.stack([cache[int(i)] for i in picks])
    m = {"frames": T, "kept_s": round(T / fps, 2), "max_frame_skew_s": skew, **peak_speeds(j, span)}
    return arrays, m


def convert(session: str | Path, labels: str | Path, out: str | Path, *, fps: float = 30.0,
            image_size: Tuple[int, int] = (192, 320), image_fit: str = "squash", parquet: str = "require",
            keep_source: Optional[str | Path] = None, overwrite: bool = False, progress=print) -> Dict[str, Any]:
    """Every task attempt (success / slip / crush) in labels.json -> one LeRobot v2.1 episode at `out`."""
    from roplay.factory.episodes import lerobot21
    from roplay.factory.episodes.dataset import EpisodeWriter

    rows = load_labels(labels)
    pieces = {p.name: p for p in (load_piece(r) for r in find_pieces(session))}
    src = Path(keep_source) if keep_source else Path(tempfile.mkdtemp(prefix="vendor_src_"))
    w = EpisodeWriter(src, fps, {"source": "vendor_teleop", "session": str(session), "image_size": list(image_size),
                                 "image_fit": image_fit, "cameras": True, "depth": False}, fresh=True)
    done = []
    for r in rows:
        if r["label"] not in TASK_LABELS:
            continue
        ps = [pieces[e] for e in r["episodes"]]
        a = Attempt(index=int(str(r["attempt"]).lstrip("A")), pieces=ps,
                    gaps_s=[round((int(q.t_ns[0]) - int(p.t_ns[-1])) / 1e9, 2) for p, q in zip(ps, ps[1:])])
        span = (float(r["span_s"][0]), float(r["span_s"][1]))
        arrays, m = attempt_arrays(a, span, fps, image_size, image_fit)
        meta = {"task": TASK.format(item=r["item"]), "item": r["item"], "kind": r.get("kind", ""), "seed": 0,
                "tables": "teleop", "ok": True,  # kept by the converter: the outcome is in `label`
                "label": r["label"], "outcome_note": r.get("outcome_note", ""), "attempt": r["attempt"],
                "episodes": r["episodes"], "gaps_s": a.gaps_s, "span_s": list(span), "source": "vendor_teleop",
                "device": "vendor Pico app (GenieLink), right arm", "fps": fps, "duration_s": m["kept_s"],
                "cameras": True, "depth": False, "action_from": "next measured state (no commands recorded)",
                "retimed": False, **{k: v for k, v in m.items() if k.startswith(("peak_", "right_arm_over"))},
                "grasp": r.get("grasp"), "max_frame_skew_s": m["max_frame_skew_s"], "receipt": None}
        line = w.add(arrays, meta)
        done.append((line["episode_index"], meta))
        progress(f"{r['attempt']} {r['label']:7s} {r['item']:22s} {m['frames']} frames, peak right arm "
                 f"{m['peak_right_arm_rad_s']} rad/s")
    rep = lerobot21.convert(src, out, include_failed=True, image_size=tuple(image_size), image_fit=image_fit,
                            parquet=parquet, overwrite=overwrite)
    annotate(Path(out), [m for _, m in done])
    if not keep_source:
        shutil.rmtree(src, ignore_errors=True)
    return rep


PER_EPISODE = ("label", "item", "attempt", "episodes", "gaps_s", "span_s", "outcome_note", "peak_right_arm_rad_s",
               "peak_left_arm_rad_s", "peak_waist_rad_s", "right_arm_over_cap_s", "grasp", "action_from", "retimed")


def annotate(out: Path, metas: Sequence[Mapping[str, Any]]) -> None:
    """Put each episode's label and attempt details into meta/episodes.jsonl and meta/roplay_source.json."""
    from roplay.factory.episodes.lerobot21 import read_jsonl, write_jsonl

    m = out / "meta"
    eps = read_jsonl(m / "episodes.jsonl")
    if len(eps) != len(metas):
        raise ValueError(f"{out}: {len(eps)} episodes written, {len(metas)} expected")
    for e, meta in zip(eps, metas):
        e.update({k: meta.get(k) for k in PER_EPISODE})
    write_jsonl(m / "episodes.jsonl", eps)
    rs = json.loads((m / "roplay_source.json").read_text())
    for e, meta in zip(rs.get("episodes_from", []), metas):
        e.update({k: meta.get(k) for k in PER_EPISODE})
    rs["vendor_teleop"] = {"action": "action[k] = observation.state[k + 1]: the recording has measured state only",
                           "speed": f"not retimed; the vendor's arm runs over our {CAP_RAD_S} rad/s cap (per-episode "
                                    "peak_*_rad_s)", "labels": list(TASK_LABELS)}
    (m / "roplay_source.json").write_text(json.dumps(rs, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session")
    ap.add_argument("--labels", default=None, help="labels.json (default: <session>/labels.json)")
    ap.add_argument("--out", default=None, help="default: <session>_lerobot")
    ap.add_argument("--attempts", action="store_true", help="print the attempts and their joint measures, no writing")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--image-size", default="192x320", help="HxW for every camera")
    ap.add_argument("--image-fit", default="squash", choices=("squash", "crop"))
    ap.add_argument("--parquet", default="require", choices=("require", "stage"))
    ap.add_argument("--keep-source", default=None, help="keep the roplay_episodes/1 copy here")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    session = Path(a.session).expanduser()
    if a.attempts:
        for att in group_attempts([load_piece(p) for p in find_pieces(session)]):
            print(json.dumps(describe(att)))
        return 0
    h, w = (int(x) for x in a.image_size.lower().split("x"))
    rep = convert(session, a.labels or session / "labels.json", a.out or session.with_name(session.name + "_lerobot"),
                  fps=a.fps, image_size=(h, w), image_fit=a.image_fit, parquet=a.parquet,
                  keep_source=a.keep_source, overwrite=a.overwrite)
    print(json.dumps({k: v for k, v in rep.items() if k != "heldout"}, indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
