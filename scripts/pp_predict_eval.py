"""Scorecard: the planner's ball prediction on the real head-stereo recordings (12-22, pp-predict).

The live sightings (the tracker's replay cache, scripts/pp_detect_score.py --variant ...) go through a ball predictor
one by one, as on the robot. At every sighting from the second of a track on, the predicted crossing of the paddle plane
(x = -1.30, rally_play.READY_X) is scored against the truth crossing (truth pass 2's fit, pp_detect_score.truth_crossing)
of the in-play flight that track ends on. Unlike pp_detect_score's contact rows, the predictions made BEFORE the truth
chain starts count too: most truth chains begin at the robot-side bounce, while the tracker follows the ball from the
opponent's side (the track the chain's sightings belong to, back to its start, up to MAX_LEAD s).

Bins: time before the crossing (lead), phase (before the net / after the net before the robot-side bounce / after that
bounce), sightings the track has seen. Flights: `--export-flights` of pp_detect_score (run once):

    PP_TRUTH=~/roplay_data/pp_truth2 PYTHONPATH=. python scripts/pp_detect_score.py data/robot/pp_1215/*_sensors \\
        --variant 'd2:1,multi,still_span,bounce_slack' --export-flights <flights.json>
    PYTHONPATH=. python scripts/pp_predict_eval.py <flights.json> --pred spin --pred spin:learn=1 --out <json>

Predictor specs (make_pred): 'ekf' (BallEKF, the twin default), 'spin' (the robot's: SpinAwareEKF, prior 'dm'), with
options after ':' as k=v joined by ',': prior=<spin_fit.prior_for kind | real>, prm=<BallParams json>, learn=1 (the
robot's bounce learning, bounce_learn.BounceLearner, fed online), launch=<launch prior json> (flight_prior).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLANE_X = -1.30  # pp_detect_score.PADDLE_PLANE_X (rally_play.READY_X)
MAX_LEAD = 1.5  # s: predictions made earlier than this before the crossing are not scored
LEAD_BINS = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.5)]
SEEN_BINS = [(2, 3), (3, 4), (4, 5), (5, 7), (7, 10), (10, 99)]
PHASES = ("before_net", "before_bounce", "after_bounce")
BOUNCE_Z = 0.15  # m: a chain whose first piece starts this low on the robot's half starts at that half's bounce
HOLDOUT = ("20261216_150301_sensors", "20261216_153004_sensors", "20261216_153525_sensors")  # pp_detect_score's


def path_crossing(ts, ps, x_plane: float = PLANE_X):
    j = np.flatnonzero((ps[:-1, 0] > x_plane) & (ps[1:, 0] <= x_plane))
    if not len(j):
        return None
    j = int(j[0])
    a = (ps[j, 0] - x_plane) / (ps[j, 0] - ps[j + 1, 0])
    return float(ts[j] + a * (ts[j + 1] - ts[j])), ps[j] + a * (ps[j + 1] - ps[j])


def crossing(f, horizon: float = MAX_LEAD + 0.3):
    """The predictor's own crossing of the paddle plane (t, P), up to 3 table bounces (the planner's path stops at 2:
    a serve before its first bounce never reaches the plane there), or None."""
    from roplay.rally import ballistics as bl
    from roplay.rally import ball_physics as bp

    fit = getattr(f, "fit", None)
    if fit is not None:
        p, v, w, _ = f._fly(fit, f.t)
        ts, ps, _, _, _ = bp.fly(p, v, w, horizon, f.prm, dt=0.002, max_bounces=3)
    else:
        ts, ps, _, _ = bl.fly(f.x[:3], f.x[3:], horizon, max_bounces=3)
    return path_crossing(ts + f.t, ps)


def parse_spec(spec: str) -> tuple:
    kind, _, opts = spec.partition(":")
    kw = dict(o.split("=", 1) for o in opts.split(",") if o)
    return kind, kw


def make_pred(spec: str):
    """(predictor, bounce learner or None, launch prior or None) for a spec (module docstring)."""
    from roplay.rally.ball_physics import BallParams

    kind, kw = parse_spec(spec)
    prm = BallParams.load(kw["prm"]) if kw.get("prm") else BallParams()
    learner = None
    if kw.get("learn") == "1":
        from roplay.rally.bounce_learn import BounceLearner

        learner = BounceLearner(e0_prior=float(prm.table_e0), e_slope=float(prm.table_e_slope))
    if kind == "ekf":
        from roplay.rally.ekf import BallEKF

        return BallEKF(), learner, prm
    if kind == "spin":
        from roplay.rally.spin_fit import SpinAwareEKF

        seg = kw.get("seg") in ("1", "rev")  # seg=rev: + the noise-aware reversal (spin_fit.segment_keys "reverse")
        rev = kw.get("seg") == "rev"
        if kw.get("real"):  # roplay.rally.flight_prior.RealPrior: fitted BallParams + the "lin:" spin prior
            from roplay.rally.flight_prior import RealPrior

            rp = RealPrior.load(kw["real"])
            prm = rp.ball_params() if not kw.get("prm") else prm
            if learner is not None:
                learner.e0_prior = float(prm.table_e0)
            prior = kw.get("prior", rp.prior_kind() if kw.get("spin", "1") == "1" else "dm")
            return SpinAwareEKF(prm, prior=prior, segment=seg, reverse_noise=rev), learner, prm
        return SpinAwareEKF(prm, prior=kw.get("prior", "dm"), segment=seg, reverse_noise=rev), learner, prm
    raise SystemExit(f"unknown predictor {spec!r}")


def _phase(stamp: float, ch: dict) -> str:
    """Where the ball is in its flight at `stamp` (truth): before the net, between the net and the robot-side bounce,
    after that bounce."""
    tb = ch.get("t_bounce")
    if tb is not None and stamp >= tb:
        return "after_bounce"
    tn = ch.get("t_net")
    if tn is not None and stamp < tn:
        return "before_net"
    return "before_bounce" if tb is not None else "after_bounce"  # (no robot-side bounce seen: a hit's chain)


def chain_times(ch: dict) -> None:
    """t_bounce: the robot-side bounce (the first piece's start, when it starts low on the robot's half; else the first
    such later piece before the crossing); t_net: when the truth flight was over the net (extrapolated back from the
    first piece with x > 0 ... or the bounce piece's back-extension is not trusted: only pieces seen over x > 0)."""
    tb = None
    for p in ch["pieces"]:
        if p["t0"] >= ch["t_cross"]:
            break
        if not p["hit"] and p["P0"] is not None and p["P0"][0] < 0 and p["P0"][2] < BOUNCE_Z:
            tb = p["t0"]
            break
    ch["t_bounce"] = tb
    tn = None
    for p in ch["pieces"]:
        P0, V0 = p.get("P0"), p.get("V0")
        if P0 and V0 and P0[0] > 0 and V0[0] < -0.5:
            tn = p["t0"] + P0[0] / -V0[0]
            break
    ch["t_net"] = tn


class _Feed:
    """One predictor over a run's sightings in order, as the robot feeds it (the bounce learner first when on)."""

    def __init__(self, spec: str, learn_dz: bool = True):
        self.f, self.learner, self.prm = make_pred(spec)
        self.learn_dz = learn_dz
        self.track, self.n_prev, self.last_t = 0, 0, None

    def _update(self, t: float, P: np.ndarray, C: np.ndarray, source: str) -> None:
        from roplay.rally.schemas import BallObservation

        self.f.update(BallObservation(stamp_s=float(t), pos_table_m=P, cov_m2=C, confidence=0.9, source=source))
        if self.f.n_updates <= 1 or self.f.n_updates < self.n_prev:  # a new track (a reset / reversal)
            self.track += 1
        self.n_prev = self.f.n_updates

    def cue(self, t: float, P, C) -> None:
        self._update(t, np.asarray(P, float), np.asarray(C, float), "cue")

    def sighting(self, lv: dict) -> None:
        st = float(lv["stamp"])
        P = np.asarray(lv["P"], float)
        lr = self.learner
        if lr is not None:
            if self.last_t is not None and st - self.last_t > 0.5 and lr.process(self.prm, max_n=3):  # idle: e0 work
                self.prm.table_e0 = lr.e0()
            lr.feed(st, P)
            if self.learn_dz:
                P = P - np.array([0.0, 0.0, lr.dz()])
        self.last_t = st
        self._update(st, P, np.asarray(lv["C"], float), "stereo")


def run_pred(spec: str, run: dict, live: List[Optional[dict]], learn_dz: bool = True,
             windows: Optional[dict] = None, inject: Optional[List[tuple]] = None) -> List[dict]:
    """Every sighting through a fresh predictor; per scored prediction: chain, lead, phase, seen, error. windows: a
    dict to fill with each chain's predictor window (the spin fit's sightings, launch cut included) at its last
    sighting before the crossing -- the flight as the predictor last saw it, for flight_prior's offline fits.
    inject: pseudo-sightings (t, P, C) fed in stamp order before the first real sighting after them (a launch cue)."""
    fd = _Feed(spec, learn_dz)
    pending = sorted(inject or [], key=lambda x: x[0])
    tracks: List[int] = []
    preds: List[Optional[tuple]] = []
    seen: List[int] = []
    for i, lv in enumerate(live):
        if lv is None:
            tracks.append(-1)
            preds.append(None)
            seen.append(0)
            continue
        while pending and pending[0][0] < float(lv["stamp"]):
            fd.cue(*pending.pop(0)[:3])
        fd.sighting(lv)
        f = fd.f
        tracks.append(fd.track)
        seen.append(int(f.n_updates))
        preds.append(crossing(f) if f.n_updates >= 2 else None)  # (rally_play.PLAN_AFTER: 2 sightings)
        ck = run["chain_of"][i]
        if windows is not None and ck is not None and hasattr(f, "obs") and lv["stamp"] < run["chains"][str(ck)]["t_cross"]:
            windows[(run["run"], ck)] = [(o[0], o[1].tolist()) for o in f.obs]
    return [row for k, ch in run["chains"].items() for row in _score_chain(run, live, int(k), ch, tracks, preds, seen)]


def _score_chain(run: dict, live, k: int, ch: dict, tracks, preds, seen) -> List[dict]:
    """The chain's scored predictions: every sighting of a track the chain's sightings belong to, 0 < lead <= MAX_LEAD."""
    idx = [i for i, c in enumerate(run["chain_of"]) if c == k]
    tr = {tracks[i] for i in idx}
    t_c, P_c = ch["t_cross"], np.asarray(ch["P_cross"], float)
    out = []
    for i, lv in enumerate(live):
        if lv is None or tracks[i] not in tr or seen[i] < 2 or not 0 < t_c - float(lv["stamp"]) <= MAX_LEAD:
            continue
        pc = preds[i]
        out.append({"run": run["run"], "chain": k, "lead": round(t_c - float(lv["stamp"]), 4), "seen": seen[i],
                    "phase": _phase(float(lv["stamp"]), ch), "on_chain": run["chain_of"][i] == k,
                    "err": None if pc is None else float(np.linalg.norm(pc[1] - P_c)),
                    "err_y": None if pc is None else float(pc[1][1] - P_c[1]),
                    "err_z": None if pc is None else float(pc[1][2] - P_c[2]),
                    "dt": None if pc is None else float(pc[0] - t_c)})
    return out


def _pct(a, q):
    return round(100 * float(np.percentile(a, q)), 1) if len(a) else None


def block(sub: List[dict]) -> dict:
    ok = [c["err"] for c in sub if c["err"] is not None]
    return {"n": len(sub), "flights": len({(c["run"], c["chain"]) for c in sub}), "no_crossing": len(sub) - len(ok),
            "p50_cm": _pct(ok, 50), "p90_cm": _pct(ok, 90), "mean_cm": round(100 * float(np.mean(ok)), 1) if ok else None,
            "share_10cm": round(float(np.mean(np.array(ok) < 0.10)), 3) if ok else None,
            "dt_p50_ms": round(1e3 * float(np.median([abs(c["dt"]) for c in sub if c["dt"] is not None])), 1) if ok else None}


def flight_mean(sub: List[dict]) -> dict:
    """Per-flight mean error (each flight weighs the same), mean +- SE over flights; a miss = no crossing = 0.5 m."""
    by: Dict[tuple, list] = {}
    for c in sub:
        by.setdefault((c["run"], c["chain"]), []).append(0.5 if c["err"] is None else min(c["err"], 0.5))
    m = np.array([np.mean(v) for v in by.values()])
    return {"flights": len(m), "mean_cm": round(100 * float(m.mean()), 2) if len(m) else None,
            "se_cm": round(100 * float(m.std(ddof=1) / np.sqrt(len(m))), 2) if len(m) > 1 else None}


def summarise(rows: List[dict]) -> dict:
    s = {"all": block(rows), "per_flight": flight_mean(rows), "by_lead": {}, "by_phase": {}, "by_seen": {},
         "phase_x_lead": {}}
    for lo, hi in LEAD_BINS:
        s["by_lead"][f"{lo:g}-{hi:g}s"] = block([c for c in rows if lo <= c["lead"] < hi])
    for ph in PHASES:
        sub = [c for c in rows if c["phase"] == ph]
        s["by_phase"][ph] = block(sub)
        s["phase_x_lead"][ph] = {f"{lo:g}-{hi:g}s": block([c for c in sub if lo <= c["lead"] < hi])
                                 for lo, hi in LEAD_BINS if any(lo <= c["lead"] < hi for c in sub)}
    for lo, hi in SEEN_BINS:
        s["by_seen"][f"{lo}-{hi - 1}" if hi - lo > 1 else str(lo)] = block([c for c in rows if lo <= c["seen"] < hi])
    s["first_scored"] = flight_first(rows)
    return s


def flight_first(rows: List[dict]) -> dict:
    """Per flight, the first prediction scored (2 sightings in) and the one at the first sighting after 0.5 s lead:
    the 'early' error a commit sees."""
    by: Dict[tuple, list] = {}
    for c in rows:
        by.setdefault((c["run"], c["chain"]), []).append(c)
    first, at_k = [], {k: [] for k in (2, 3, 4, 6)}
    for v in by.values():
        v = sorted(v, key=lambda c: -c["lead"])
        first.append(v[0])
        for k in at_k:
            w = [c for c in v if c["seen"] == k]
            if w:
                at_k[k].append(w[0])
    return {"first": {**block(first), "lead_p50_s": round(float(np.median([c["lead"] for c in first])), 3) if first else None},
            **{f"seen_{k}": {**block(w), "lead_p50_s": round(float(np.median([c["lead"] for c in w])), 3) if w else None}
               for k, w in at_k.items()}}


def paired(rows_a: List[dict], rows_b: List[dict]) -> dict:
    """Per-flight mean error (flight_mean's miss rule) of b minus a, over the flights both scored: mean +- SE."""
    def per(rows):
        by: Dict[tuple, list] = {}
        for c in rows:
            by.setdefault((c["run"], c["chain"]), []).append(0.5 if c["err"] is None else min(c["err"], 0.5))
        return {k: float(np.mean(v)) for k, v in by.items()}

    a, b = per(rows_a), per(rows_b)
    d = np.array([b[k] - a[k] for k in a if k in b])
    return {"flights": len(d), "diff_cm": round(100 * float(d.mean()), 2) if len(d) else None,
            "se_cm": round(100 * float(d.std(ddof=1) / np.sqrt(len(d))), 2) if len(d) > 1 else None,
            "better": int((d < -0.005).sum()), "worse": int((d > 0.005).sum())}


def load(flights: str) -> tuple:
    ex = json.loads(Path(flights).read_text())
    runs = ex["runs"]
    lives = {}
    for r in runs:
        lives[r["run"]] = json.loads((Path(ex["cache"]) / f"{r['run']}.json").read_text())["live"]
        for ch in r["chains"].values():
            chain_times(ch)
    return runs, lives


def flight_windows(runs: List[dict], lives: dict, spec: str = "spin", min_n: int = 8) -> list:
    """FlightObs per chain from the predictor's last window before its crossing, its head trimmed to the launch
    (flight_prior.trim_launch; not the online segment rule, which also cuts at a bounce the default physics misses)."""
    from roplay.rally.flight_prior import FlightObs, trim_launch

    out = []
    for r in runs:
        win: dict = {}
        run_pred(spec, r, lives[r["run"]], windows=win)
        cam = np.asarray(r["T_cam"], float)[:3, 3]
        for (run, ck), obs in sorted(win.items()):
            if len(obs) >= min_n:
                fo = trim_launch(FlightObs(np.array([o[0] for o in obs]), np.array([o[1] for o in obs]), cam,
                                           name=f"{run}#{ck}", group=run), min_n=min_n)
                if fo is not None:
                    out.append(fo)
    return out


def _fit_one(args):
    flights, out = args
    from roplay.rally.flight_prior import fit_real_prior

    rp, info = fit_real_prior(flights, log=lambda m: None)
    rp.note += f"; groups {sorted({f.group for f in flights})}"
    rp.save(out)
    return out, rp, info


def fit_stage(a, runs: List[dict], lives: dict) -> int:
    """--fit DIR: real_prior_all.json (all flights) and real_prior_loro_<run>.json (every run's flights left out), then
    the online predictor with each held-out run's prior against the base, paired by flight."""
    from multiprocessing import Pool

    d = Path(a.fit)
    d.mkdir(parents=True, exist_ok=True)
    flights = flight_windows(runs, lives)
    print(f"{len(flights)} flight windows ({sorted({f.group[9:15] for f in flights})})")
    groups = sorted({f.group for f in flights})
    jobs = [(flights, str(d / "real_prior_all.json"))] + \
        [([f for f in flights if f.group != g], str(d / f"real_prior_loro_{g}.json")) for g in groups]
    with Pool(min(2, len(jobs))) as pool:
        done = pool.map(_fit_one, jobs)
    for out, rp, info in done:
        print(Path(out).name, rp.params, {k: round(v, 2) for k, v in rp.spin.items()}, "cost", round(info["trace"][-1]["cost"], 3),
              "from", round(info["trace"][0]["cost"], 3))
        if out.endswith("_all.json"):
            Path(out.replace(".json", "_fits.json")).write_text(json.dumps(info, indent=1))
    base = a.pred[0] if a.pred else "spin:seg=1"
    res = {"base": base, "rows": {}}
    for cand in (a.cand or ["real={prior}", "real={prior},spin=0", "real={prior},learn=1"]):
        ra, rb = [], []
        for r in runs:
            pf = d / f"real_prior_loro_{r['run']}.json"
            if not pf.exists():
                continue
            spec_b = base + ("," if ":" in base else ":") + cand.format(prior=pf)
            ra += run_pred(base, r, lives[r["run"]])
            rb += run_pred(spec_b, r, lives[r["run"]])
        res["rows"][cand] = {"base": summarise(ra), "cand": summarise(rb), "paired": paired(ra, rb)}
        p = res["rows"][cand]["paired"]
        print(f"held-out (leave-one-run-out) {cand}: per-flight {p['diff_cm']:+} +- {p['se_cm']} cm "
              f"({p['better']} better / {p['worse']} worse of {p['flights']})")
        for name in ("by_lead", "by_phase"):
            for k in res["rows"][cand]["base"][name]:
                x, y = res["rows"][cand]["base"][name][k], res["rows"][cand]["cand"][name][k]
                print(f"   {k}: {x['p50_cm']}/{x['p90_cm']} nx {x['no_crossing']} -> {y['p50_cm']}/{y['p90_cm']} nx {y['no_crossing']}")
    (d / "loro_eval.json").write_text(json.dumps(res, indent=1))
    return 0


L_WR, R_WR = 9, 10  # COCO wrists in RTMW's 133 keypoints
CUE_LAT_M, CUE_RAY_M = 0.10, 0.5  # the launch cue's sigma across / along the left camera's ray (wrist -> blade; depth)


def _ray(calib: dict, T_cam: np.ndarray, uv) -> np.ndarray:
    """Unit ray (table frame) through a left-image pixel (the rig's rational distortion undone)."""
    import cv2

    fx, fy, cx, cy = calib["intrinsics"]["left"]["intrinsic"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    D = np.array(calib["intrinsics"]["left"]["distortion"], float)
    x, y = cv2.undistortPoints(np.array([[uv]], float), K, D)[0, 0]
    d = T_cam[:3, :3] @ np.array([x, y, 1.0])
    return d / np.linalg.norm(d)


def launch_cues(runs: List[dict], lives: dict, strokes: str, pose_dir: str, truth_dir: str) -> Dict[str, list]:
    """run -> [(t_hit, P, C, stroke)] from the opponent's pose alone (no ball truth): the bat wrist's image-speed peak
    in the 20 frames before the stroke's first truth frame is the hit; the launch point is on the left camera's ray
    through that wrist, at the range of the first live sighting after it (CUE_LAT_M / CUE_RAY_M)."""
    calib = json.loads((ROOT / "docs" / "research" / "pp_detect_truth_calib.json").read_text())
    out: Dict[str, list] = {}
    for st in json.loads(Path(strokes).read_text()):
        run = next((r for r in runs if r["run"] == st["run"]), None)
        pf = Path(pose_dir) / st["run"] / "pose.json"
        if run is None or not pf.exists():
            continue
        stamps = np.load(Path(truth_dir) / st["run"] / "cands.npz")["stamps"]
        fr = {f["i"]: f for f in json.loads(pf.read_text())["frames"] if f["side"] == "l" and f.get("people")}
        best = None
        for wr in (L_WR, R_WR):
            ii = [i for i in range(st["i_first"] - 20, st["i_first"] + 1) if i in fr and i - 1 in fr]
            for i in ii:
                a = max(fr[i]["people"], key=lambda p: p["score"])["kp"][wr]
                b = max(fr[i - 1]["people"], key=lambda p: p["score"])["kp"][wr]
                v = float(np.hypot(a[0] - b[0], a[1] - b[1]))
                if best is None or v > best[0]:
                    best = (v, i, a[:2])
        if best is None:
            continue
        t_h = float(stamps[best[1]])
        live = lives[st["run"]]
        nxt = next((lv for lv in live if lv is not None and lv["stamp"] > t_h), None)
        if nxt is None:
            continue
        T_cam = np.asarray(run["T_cam"], float)
        u = _ray(calib, T_cam, best[2])
        rng = float(np.linalg.norm(np.asarray(nxt["P"]) - T_cam[:3, 3]))
        P = T_cam[:3, 3] + u * rng
        C = CUE_LAT_M ** 2 * np.eye(3) + (CUE_RAY_M ** 2 - CUE_LAT_M ** 2) * np.outer(u, u)
        out.setdefault(st["run"], []).append((t_h, P, C, st["i_first"]))
    return out


def launch_real(a, runs: List[dict], lives: dict) -> int:
    """--launch-real STROKES: the base predictor vs the same with the pose launch cue, on the serves' flights, scored
    by real sightings since the cue's hit time."""
    cues = launch_cues(runs, lives, a.launch_real, a.pose_dir, a.truth_dir)
    base = (a.pred or ["spin:seg=1"])[0]
    res = {"base": base, "cues": sum(len(v) for v in cues.values()), "by_k": {}}
    rows = {"base": [], "cue": []}
    for r in runs:
        cs = cues.get(r["run"], [])
        if not cs:
            continue
        for name, inj in (("base", None), ("cue", [c[:3] for c in cs])):
            for row in run_pred(base, r, lives[r["run"]], inject=inj):
                t = r["chains"][str(row["chain"])]["t_cross"] - row["lead"]
                th = max([c[0] for c in cs if c[0] < t and t - c[0] < 1.5], default=None)
                if th is None:
                    continue
                row["k"] = sum(1 for lv in lives[r["run"]] if lv is not None and th < lv["stamp"] <= t + 1e-6)
                rows[name].append(row)
    for k in range(1, 9):
        ka = [c for c in rows["base"] if c["k"] == k]
        kb = [c for c in rows["cue"] if c["k"] == k]
        res["by_k"][k] = {"base": block(ka), "cue": block(kb), "paired": paired(ka, kb)}
        p = res["by_k"][k]["paired"]
        print(f"k {k}: base {block(ka)['p50_cm']}/{block(ka)['p90_cm']} nx {block(ka)['no_crossing']} -> cue "
              f"{block(kb)['p50_cm']}/{block(kb)['p90_cm']} nx {block(kb)['no_crossing']}; paired {p['diff_cm']} +- "
              f"{p['se_cm']} cm ({p['flights']} flights)")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("flights", help="pp_detect_score --export-flights output")
    ap.add_argument("--pred", action="append", default=None, help="predictor spec (repeatable; module docstring)")
    ap.add_argument("--split", default="all", choices=["all", "heldout", "train"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", default=None, help="also write every scored prediction here (json)")
    ap.add_argument("--fit", default=None, help="fit flight_prior.RealPrior to the flights (all + leave-one-run-out) "
                    "into this directory, then score the held-out runs (fit_stage)")
    ap.add_argument("--launch-real", default=None, help="pp_intent_pose strokes.json: score the pose launch cue on "
                    "the real serves (launch_real)")
    ap.add_argument("--pose-dir", default=str(Path.home() / "roplay_data" / "pp_anticipate"))
    ap.add_argument("--truth-dir", default=str(Path.home() / "roplay_data" / "pp_truth2"))
    ap.add_argument("--cand", action="append", default=None, help="--fit: candidate options added to the base spec, "
                    "{prior} = the held-out run's prior file")
    a = ap.parse_args(argv)
    runs, lives = load(a.flights)
    if a.split == "heldout":
        runs = [r for r in runs if r["run"] in HOLDOUT]
    elif a.split == "train":
        runs = [r for r in runs if r["run"] not in HOLDOUT]
    if a.fit:
        return fit_stage(a, runs, lives)
    if a.launch_real:
        return launch_real(a, runs, lives)
    res, all_rows = {}, {}
    for spec in a.pred or ["spin"]:
        rows = [c for r in runs for c in run_pred(spec, r, lives[r["run"]])]
        res[spec] = summarise(rows)
        all_rows[spec] = rows
        s = res[spec]
        print(f"== {spec}: {s['all']['n']} predictions, {s['all']['flights']} flights; per-flight mean "
              f"{s['per_flight']['mean_cm']} +- {s['per_flight']['se_cm']} cm")
        for name in ("by_lead", "by_phase", "by_seen"):
            print("  " + name + ": " + "; ".join(f"{k} {v['p50_cm']}/{v['p90_cm']} (n {v['n']}, nx {v['no_crossing']})"
                                                for k, v in s[name].items()))
        print("  first: " + "; ".join(f"{k} {v['p50_cm']}/{v['p90_cm']} lead {v['lead_p50_s']} (n {v['n']})"
                                      for k, v in s["first_scored"].items()))
        if spec != (a.pred or ["spin"])[0]:
            s["paired_vs_first"] = p = paired(all_rows[(a.pred or ["spin"])[0]], rows)
            print(f"  paired vs {(a.pred or ['spin'])[0]}: {p['diff_cm']:+} +- {p['se_cm']} cm per flight "
                  f"({p['better']} better / {p['worse']} worse)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"flights": a.flights, "split": a.split, "plane_x": PLANE_X, "results": res},
                                          indent=1))
    if a.rows:
        Path(a.rows).write_text(json.dumps(all_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
