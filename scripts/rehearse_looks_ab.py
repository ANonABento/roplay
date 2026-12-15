"""Time and fingerprint rehearsals of saved looks as the voice session runs them (RehearsedSkills.run_rehearsal: the
right arm, then the left on a refusal; record on; merge_lift off; the session cap), one jsonl row per case: wall and
CPU seconds and a hash of every run's decision (verdict, why, hits, grip, drop, tries, the gate's clearances, sim time,
grips tried, grip geometry, slip risk, the rest pose and the recorded trajectory). Run it twice with an env switch
flipped (e.g. ROPLAY_IK_MEMO=0 / 1) and compare the hashes and times (docs/research/rehearse_speed_1215.md).

    # cases from a live session's receipts (a4/picks/<stamp>_<item>.json: their scene_file and item), all from one
    # start pose (the receipts don't keep theirs)
    python scripts/rehearse_looks_ab.py --picks /data/roplay/a4/picks --joints tucked.json --out ab.jsonl [--label x]
    # or a cases file: [{"name", "scene" (scene.yaml), "item", "joints" ({joint: rad}), "cap" (rad/s, default 1.5)}]
    python scripts/rehearse_looks_ab.py --cases cases.json --out ab.jsonl [--both-arms] [--warm] [--only a,b]

It runs the roplay of the checkout it sits in (pinned on sys.path, checked and printed at start: unpinned, the venv's
editable install -- another checkout -- was imported). On the robot: taskset -c 11-13
(the voice process' cores), ROPLAY_DATA set to a scratch copy (the grip prior and item memory are read from it), never
while a session runs. Nothing moves: twin only."""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this checkout's roplay, not an installed one (the venv's editable install is another)


def fingerprint(r):
    c = {k: v for k, v in (r.get("clearance") or {}).items() if k != "cost_s"}  # (cost_s: wall time)
    g = lambda x: ((r.get(x) or {}).get("data") or {})  # noqa: E731
    traj = r.get("traj")
    return dict(ok=r.get("ok"), why=str(r.get("why")), hits=r.get("hits"), grip=g("pick").get("grip"),
                drop=g("drop").get("spot"), tries=r.get("tries"), clearance=c, t_sim_s=r.get("t_sim_s"),
                grips=[[x.get("grip"), x.get("result")] for x in r.get("grips") or []],
                geom=g("pick").get("grip_geom"), slip=r.get("slip_risk"), rest=r.get("rest"),
                traj=hashlib.sha1(json.dumps(traj, sort_keys=True, default=str).encode()).hexdigest()[:12] if traj else None)


def run_case(c, both_arms=False):
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load, pose_stds

    meas = load(c["scene"])
    memo: dict = {}  # (the session's look memo: one per look)
    runs = []
    t0, c0 = time.perf_counter(), time.process_time()
    for arms in ((["left", "right"],) if both_arms else (["right"], ["left"])):
        out = rehearse_grips(meas, c["item"], c["joints"], torso=False, arms=arms, avoid=[], cap_rad_s=c.get("cap", 1.5),
                             record=True, pose_std=pose_stds(meas), merge_lift=False, rest=None, ready=False, memo=memo)
        runs.append({"arms": arms, "fp": json.loads(json.dumps(fingerprint(out), default=str)),
                     "timing": json.loads(json.dumps(out.get("timing"), default=str))})
        if out.get("ok"):
            break
    return runs, time.perf_counter() - t0, time.process_time() - c0


def cases_from_picks(picks: str, joints: dict):
    out = []
    for f in sorted(glob.glob(os.path.join(picks, "*.json"))):
        if f.endswith((".gate.json", ".traj.json")):
            continue
        d = json.loads(Path(f).read_text())
        sf = d.get("scene_file")
        if not sf or not d.get("item"):
            continue
        p = Path(sf)
        if not p.is_absolute():  # (a relative scene_file: against the receipt's folder, never the working directory)
            p = Path(f).resolve().parent / p
        if p.exists():
            out.append({"name": Path(f).stem, "scene": str(p), "item": d["item"], "joints": joints})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases")
    ap.add_argument("--picks")
    ap.add_argument("--joints", help="a json file of start joints (for --picks)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=os.environ.get("CODE_LABEL", ""))
    ap.add_argument("--only", default="")
    ap.add_argument("--both-arms", action="store_true", help="arms left+right in one run (the scorecard's way)")
    ap.add_argument("--warm", action="store_true", help="rehearse the first case once untimed first (a warm process)")
    a = ap.parse_args()
    import roplay

    got = Path(roplay.__file__).resolve()
    assert got.is_relative_to(REPO), f"imported {got}, not this checkout's ({REPO})"
    print(f"roplay from {got}", flush=True)
    cases = json.loads(Path(a.cases).read_text()) if a.cases else \
        cases_from_picks(a.picks, json.loads(Path(a.joints).read_text()))
    only = set(x for x in a.only.split(",") if x)
    if only:
        cases = [c for c in cases if c["name"] in only]
    if a.warm and cases:
        run_case(cases[0], a.both_arms)
    with open(a.out, "a") as fo:
        for c in cases:
            runs, wall, cpu = run_case(c, a.both_arms)
            h = hashlib.sha1(json.dumps([r["fp"] for r in runs], sort_keys=True).encode()).hexdigest()[:12]
            row = dict(name=c["name"], label=a.label, wall=round(wall, 2), cpu=round(cpu, 2), hash=h, runs=runs)
            fo.write(json.dumps(row, default=str) + "\n")
            fo.flush()
            print(f"{a.label:8s} {c['name']:32s} {wall:6.2f} s (cpu {cpu:6.2f}) {h} "
                  + " ".join(f"{'PASS' if r['fp']['ok'] else 'FAIL'}:{r['fp']['grip']}" for r in runs), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
