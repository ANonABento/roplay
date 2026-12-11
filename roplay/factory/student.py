"""Running an episode-format student (roplay_episodes/1): the frames it sees must be the frames it was trained on.

A factory student reads frames in the dataset's own keys (`EpisodeRecorder.observe()`): the 21-d state, the
images at the dataset's size and fit, the task line, at the dataset's frame rate. Three things decide those, and
they must agree; a disagreement is an error (`ObsMismatch`), never a silent resample:

- the manifest: `policy.rate_hz` (the student acts at the rate its frames were recorded at) and `policy.obs`
  (fps, image_size, image_fit);
- the training dataset's meta: a roplay_episodes/1 folder (meta/info.json: fps, image feature shapes, config
  image_size / image_fit) or a LeRobot v2.1 folder from lerobot21.py (meta/info.json fps + video shapes,
  meta/roplay_source.json image_fit). Which dataset: `provenance.dataset`, else `weights` when it is a dataset
  folder (the test-only replay policy), else the one the caller passes (the gate: the job's teacher dataset);
- the recorder's defaults (COLOR_CAMS sizes) for whatever nobody declares.

    cfg = obs_config(manifest, datasets=[job_teacher_dataset])   # ObsConfig or ObsMismatch
    EpisodeRecorder(fps=cfg.fps, image_size=cfg.image_size(), image_fit=cfg.fit)

`StudentPolicy` is a registry `Policy` around such a student that builds the frame from the registry's own
`Observation` (any robot: the real one's camera frames fitted to the dataset's size with the converter's
`fit_image`; the state through `G2Adapter`), so a factory student can run outside the twin. The factory gate
uses its subclass `gate.EpisodeFormatPolicy`, which takes the frame from the twin's recorder instead (FastCams:
the same lens, rendered at the dataset's size).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.episodes.adapter import GRIP_SLICE, GRIPPERS, G2Adapter
from roplay.factory.episodes.dataset import FORMAT
from roplay.factory.episodes.recorder import COLOR_CAMS, DEPTH_CAMS, IMAGE_FITS, fit_image
from roplay.skills.manifest import ActionChunk, Observation, SkillContext, SkillManifest

SHORT = {"head": "observation.images.head", "wrist_left": "observation.images.wrist_left",
         "wrist_right": "observation.images.wrist_right"}  # (lerobot21.VIDEO_KEYS: modality.json's short names)


class ObsMismatch(ValueError):
    """The manifest and the training dataset disagree on how the student's frames look."""


@dataclass
class ObsConfig:
    fps: float
    sizes: Dict[str, Tuple[int, int]]  # colour dataset key -> (h, w), all three
    fit: str
    sources: List[str] = field(default_factory=list)  # where each setting came from (plain words)
    shadows: bool = True  # the twin's colour shadows, as in the training frames (a twin render setting only)

    def image_size(self) -> Dict[str, Tuple[int, int]]:
        """For EpisodeRecorder(image_size=...)."""
        return dict(self.sizes)

    def cams(self) -> Tuple[Dict[str, tuple], Dict[str, tuple]]:
        """(colour, depth) dataset key -> (robot camera, (h, w)), as the recorder's camera_sizes gives them."""
        color = {k: (COLOR_CAMS[k][0], tuple(self.sizes[k])) for k in COLOR_CAMS}
        depth = {k: (cam, tuple(self.sizes["observation.images.head"])) for k, (cam, _) in DEPTH_CAMS.items()}
        return color, depth

    def as_dict(self) -> Dict[str, Any]:
        return {"fps": self.fps, "image_size": {k: list(v) for k, v in self.sizes.items()}, "image_fit": self.fit,
                "shadows": self.shadows, "sources": list(self.sources)}


def _sizes(spec: Any, where: str) -> Dict[str, Tuple[int, int]]:
    """(h, w) | "HxW" | {dataset key or short name: (h, w)} -> {dataset key: (h, w)} (only the keys given)."""
    if spec is None:
        return {}
    if isinstance(spec, str):
        h, w = spec.lower().split("x")
        spec = (int(h), int(w))
    if isinstance(spec, Mapping):
        out = {}
        for k, v in spec.items():
            key = SHORT.get(str(k), str(k))
            if key not in COLOR_CAMS:
                raise ObsMismatch(f"{where}: image_size key {k!r} is not one of {sorted(SHORT)} / {sorted(COLOR_CAMS)}")
            out[key] = _hw(v, where)
        return out
    hw = _hw(spec, where)
    return {k: hw for k in COLOR_CAMS}


def _hw(v: Any, where: str) -> Tuple[int, int]:
    try:
        h, w = (int(x) for x in v)
    except (TypeError, ValueError):
        raise ObsMismatch(f"{where}: image size {v!r} is not (height, width)") from None
    if h <= 0 or w <= 0:
        raise ObsMismatch(f"{where}: image size {v!r} is not (height, width)")
    return h, w


def dataset_obs_meta(root: str | Path) -> Optional[Dict[str, Any]]:
    """What a dataset folder says about its frames: {"fps", "sizes" {key: (h, w)}, "fit" (or None), "where"}.
    None when it is not a dataset folder this knows (roplay_episodes/1, LeRobot v2.1 from lerobot21.py)."""
    p = Path(str(root)).expanduser()
    info_p = p / "meta" / "info.json"
    if not info_p.is_file():
        return None
    info = json.loads(info_p.read_text())
    out: Dict[str, Any] = {"fps": float(info["fps"]) if "fps" in info else None, "sizes": {}, "fit": None,
                           "shadows": None, "where": str(info_p)}
    feats = info.get("features") or {}
    for k in COLOR_CAMS:
        f = feats.get(k)
        if isinstance(f, Mapping) and len(f.get("shape") or []) >= 2:
            out["sizes"][k] = (int(f["shape"][0]), int(f["shape"][1]))
    if info.get("format") == FORMAT:
        cfg = info.get("config") or {}
        if isinstance(cfg.get("shadows"), bool):
            out["shadows"] = cfg["shadows"]
        if cfg.get("image_size") is not None:  # (recorded without cameras: no image features, the setting is here)
            for k, hw in _sizes(cfg["image_size"], str(info_p)).items():
                out["sizes"].setdefault(k, hw)
            out["fit"] = cfg.get("image_fit", "squash")
        elif not out["sizes"] and cfg:
            # recorded with the recorder's defaults (image_size is written only when set)
            out["sizes"] = {k: tuple(hw) for k, (_, hw) in COLOR_CAMS.items()}
            out["fit"] = "squash"
        elif out["sizes"]:
            out["fit"] = "squash"  # the recorder's default
        return out
    if str(info.get("codebase_version", "")).startswith("v2"):
        src = p / "meta" / "roplay_source.json"
        if src.is_file():
            try:
                s = json.loads(src.read_text())
                opts = s.get("options") or s
                out["fit"] = opts.get("image_fit")
                sh = opts.get("shadows")
                if not isinstance(sh, bool) and s.get("source"):  # (converted before the converter kept it)
                    src_meta = dataset_obs_meta(s["source"]) if Path(str(s["source"])).is_dir() else None
                    sh = src_meta["shadows"] if src_meta else None
                out["shadows"] = sh if isinstance(sh, bool) else None
            except (ValueError, AttributeError):
                pass
        return out
    return None


def training_datasets(m: SkillManifest, extra: Sequence[str | Path] = ()) -> List[Path]:
    """Candidate training datasets, first = the one that counts: provenance.dataset, weights (if a dataset
    folder), then `extra` (the caller's, e.g. the job's teacher dataset)."""
    out = []
    for ref in (m.provenance.dataset, m.weights, *extra):
        if ref and (Path(str(ref)).expanduser() / "meta" / "info.json").is_file():
            out.append(Path(str(ref)).expanduser())
    return out


def obs_config(m: SkillManifest, datasets: Sequence[str | Path] = ()) -> ObsConfig:
    """The frames' settings for student `m` (module doc). Raises ObsMismatch, naming both sides, on any
    disagreement between the manifest and the training dataset (the first of `training_datasets`)."""
    if m.policy is None:
        raise ObsMismatch(f"{m.name}: not a policy (no policy block)")
    spec, obs = m.policy, m.policy.obs
    rate = float(spec.rate_hz)
    sources: List[str] = []
    ds = training_datasets(m, datasets)
    meta = dataset_obs_meta(ds[0]) if ds else None
    # rate
    if obs is not None and obs.fps is not None and abs(obs.fps - rate) > 1e-9:
        raise ObsMismatch(f"{m.name}: policy.rate_hz {rate:g} but policy.obs.fps {obs.fps:g}")
    if meta is not None and meta["fps"] is not None and abs(meta["fps"] - rate) > 1e-6:
        raise ObsMismatch(f"{m.name}: the policy runs at {rate:g} Hz (policy.rate_hz) but its training dataset was "
                          f"recorded at {meta['fps']:g} Hz ({meta['where']}). Nothing is resampled: record / convert "
                          f"at the policy's rate, or fix the manifest.")
    sources.append(f"fps {rate:g}: policy.rate_hz" + (f" = {meta['where']}" if meta and meta["fps"] else ""))
    # image sizes
    declared = _sizes(obs.image_size, f"{m.name} policy.obs") if obs is not None else {}
    have = dict(meta["sizes"]) if meta else {}
    needed = [k for k, (cam, _) in COLOR_CAMS.items() if cam in m.needs.cameras] or list(COLOR_CAMS)
    for k in needed:
        if k in declared and k in have and tuple(declared[k]) != tuple(have[k]):
            raise ObsMismatch(f"{m.name}: {k} is {declared[k][0]}x{declared[k][1]} in the manifest (policy.obs.image_size) "
                              f"but {have[k][0]}x{have[k][1]} in its training dataset ({meta['where']})")
    sizes = {k: tuple(hw) for k, (_, hw) in COLOR_CAMS.items()}
    sizes.update(have)
    sizes.update(declared)
    sources.append("image size: " + (("policy.obs.image_size" + (" = dataset" if have else "")) if declared
                                     else ("the dataset's meta" if have else "the recorder's defaults")))
    # fit
    fit_d = obs.image_fit if obs is not None else None
    fit_m = meta["fit"] if meta else None
    if fit_d and fit_m and fit_d != fit_m:
        raise ObsMismatch(f"{m.name}: image_fit {fit_d!r} in the manifest but {fit_m!r} in its training dataset "
                          f"({meta['where']})")
    fit = fit_d or fit_m or "squash"
    if fit not in IMAGE_FITS:
        raise ObsMismatch(f"{m.name}: image_fit {fit!r} is not one of {IMAGE_FITS}")
    sources.append(f"image fit {fit}: " + ("policy.obs" if fit_d else "the dataset's meta" if fit_m else "default"))
    # the twin's colour shadows: frames rendered with and without them differ by ~12 grey levels on average, enough
    # that a student trained on one walks off on the other (run pick_v1_c, 12-08: the gate rendered with shadows, the
    # dataset had none, and the arm went the wrong way from the first second, on its own training tables)
    sh_d = obs.shadows if obs is not None else None
    sh_m = meta["shadows"] if meta else None
    if sh_d is not None and sh_m is not None and sh_d != sh_m:
        raise ObsMismatch(f"{m.name}: shadows {sh_d} in the manifest (policy.obs.shadows) but {sh_m} in its training "
                          f"dataset ({meta['where']})")
    shadows = sh_d if sh_d is not None else sh_m if sh_m is not None else True
    sources.append(f"shadows {shadows}: " + ("policy.obs" if sh_d is not None else "the dataset's meta"
                                             if sh_m is not None else "default (NOT known from the dataset)"))
    return ObsConfig(fps=rate, sizes=sizes, fit=fit, sources=sources, shadows=shadows)


def episode_student(impl) -> Optional[Any]:
    """The episode-format student inside `impl`: impl itself, or impl.student (a StudentPolicy), else None."""
    if getattr(impl, "obs_format", None) == FORMAT:
        return impl
    s = getattr(impl, "student", None)
    return s if getattr(s, "obs_format", None) == FORMAT else None


def task_line(ctx: SkillContext) -> str:
    """The task line a pick student was trained on (teacher.task_words), from the item's label, or args['task']."""
    if ctx.args.get("task"):
        return str(ctx.args["task"])
    o = next(iter(ctx.objects.values()), None)
    kind = (o.label if o is not None else "item").replace("_", " ")
    return f"Pick up the {kind} and put it into the bin."


class StudentPolicy:
    """A registry Policy around an episode-format student (module doc). `observe` (on the control thread, at the
    observation instant) builds the frame; `act` hands it to the student and turns its (K, 21) rows into an
    ActionChunk (G2Adapter.to_chunk: 19 joint targets, a gripper command only when it changes)."""

    def __init__(self, student, cfg: Optional[ObsConfig] = None, info: Optional[Mapping[str, Any]] = None,
                 images: Optional[Sequence[str]] = None):
        self.student, self.cfg = student, cfg
        self.info = dict(info or {})
        self.images = list(images) if images is not None else None
        self.ad: Optional[G2Adapter] = None
        self.frame_spec: Optional[Dict[str, Any]] = None  # keys -> shapes of the first frame (what the student saw)

    # --- the registry's Policy ---
    def reset(self, ctx: SkillContext) -> None:
        self.ad = G2Adapter(ctx.robot.profile)
        if self.cfg is None:
            self.cfg = obs_config(ctx.manifest)
        if self.images is None:
            color, _ = self.cfg.cams()
            self.images = [k for k, (cam, _) in color.items() if cam in ctx.manifest.needs.cameras]
        self.info = {"task": task_line(ctx), **self.info}
        self.student.reset(dict(self.info))

    def observe(self, obs: Optional[Observation]) -> Dict[str, Any]:
        f = self.frame(obs)
        if self.frame_spec is None:
            self.frame_spec = {k: list(np.shape(v)) for k, v in f.items() if k.startswith("observation.")}
        return f

    def frame(self, obs: Observation) -> Dict[str, Any]:
        """The dataset-format frame from the registry's Observation (any robot)."""
        ad, cfg = self.ad, self.cfg
        try:
            j = {n: float(obs.joints[n]) for n in ad.joints}
            c = {n: float(obs.commanded[n]) for n in ad.joints}
        except KeyError as e:
            raise ValueError(f"the student needs all 19 G2 joints in its manifest's commands; missing {e}") from None
        grip = {g: float(obs.end_effectors[g].position[0]) for g in GRIPPERS}
        gcmd = {g: float(obs.ee_commanded[g][0]) if g in obs.ee_commanded else grip[g] for g in GRIPPERS}
        f: Dict[str, Any] = {"timestamp": float(obs.t), "frame_index": int(round(obs.t * cfg.fps)),
                             "task": self.info.get("task"), "observation.state": ad.to_vector(j, grip),
                             "observation.commanded": ad.to_vector(c, gcmd)}
        color, depth = cfg.cams()
        for key in self.images:
            d = key in depth
            cam, hw = (depth if d else color)[key]
            if cam not in obs.frames:
                raise ValueError(f"the student reads {key} from camera {cam}, which is not in needs.cameras")
            f[key] = fit_image(np.asarray(obs.frames[cam].image), hw, cfg.fit, depth=d)
        return f

    def act(self, x) -> ActionChunk:
        f = x if isinstance(x, Mapping) else self.observe(x)
        got = self.student.act(f)
        if isinstance(got, Mapping):
            q, done, ok, say = got["action"], bool(got.get("done", False)), bool(got.get("ok", True)), str(got.get("say", ""))
        else:
            q, done, ok, say = got, False, True, ""
        q = np.asarray(q, np.float64).reshape(-1, 21)
        grip = dict(zip(GRIPPERS, map(float, f["observation.commanded"][GRIP_SLICE]), strict=True))
        return self.ad.to_chunk(q, last_grip=grip, done=done, ok=ok, say=say)
