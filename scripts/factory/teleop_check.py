"""Check teleop recordings before they go into a factory job (roplay/factory/teleop): the operator's tool.

    python scripts/factory/teleop_check.py <folder of recordings> [--fps 30] [--limits '{"max_idle_s": 3}']
        [--json report.json] [--dataset <out>]

Runs the intake's checks on every recording under the folder (one folder per episode, roplay_teleop/1) and prints
one line per episode: ok, or why it was rejected, with its length and the worst measures. Writes nothing unless
--dataset (the checked episodes as an episode dataset, what the job's teacher stage makes) or --json is given.
Exit code: 0 every recording passed, 1 some were rejected, 2 none found.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory.teleop import intake as I  # noqa: E402
from roplay.factory.teleop import validate as V  # noqa: E402
from roplay.factory.teleop.recording import find_recordings  # noqa: E402


def line(row) -> str:
    m = row["measures"]
    head = f"{row['name']:28s} {'ok  ' if row['ok'] else 'REJ '}"
    if m.get("kept_s") is not None:
        head += (f"{m['kept_s']:5.1f} s  top {m.get('top_commanded_speed_rad_s', 0):.2f} rad/s  pause "
                 f"{m.get('longest_pause_s', 0):.1f} s  ")
    if m.get("operator_ok") is False:
        head += "(operator: not done)  "
    why = "; ".join(f"{p['check']}: {p['why']}" for p in row["problems"])
    warn = "; ".join(f"{w['check']}: {w['why']}" for w in row["warnings"])
    return head + why + (f"  [note: {warn}]" if warn and not why else "")


def main(argv=None) -> int:
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--fps", type=float, default=30.0, help="the training rate (the job's stage_options.teacher.fps)")
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--limits", default="{}", help="JSON overrides of IntakeLimits (as stage_options.teacher.limits)")
    ap.add_argument("--image-size", default="192x320")
    ap.add_argument("--dataset", type=Path, default=None, help="also write the accepted episodes here")
    ap.add_argument("--json", type=Path, default=None, help="write the full report here")
    a = ap.parse_args(argv)
    found = find_recordings(a.folder)
    if not found:
        print(f"no recordings under {a.folder} (a recording is a folder with meta.json and joints.npz)")
        return 2
    profile = load_profile(a.profile)
    limits = V.default_limits(profile, a.fps, cameras=list(I.camera_keys()), **json.loads(a.limits))
    h, w = (int(x) for x in a.image_size.lower().split("x"))
    with tempfile.TemporaryDirectory() as tmp:
        rep = I.ingest(found, a.dataset or Path(tmp) / "ds", profile, limits, image_size=(h, w),
                       progress=lambda row: print(line(row), flush=True))
    rej = ", ".join(f"{k} x{v}" for k, v in rep["rejected_by_check"].items()) or "none"
    print(f"\n{rep['accepted']} of {rep['given']} accepted ({rep['ok']} done, {rep['not_done']} not done by the operator) "
          f"on {len(rep['layouts'])} layouts, {rep['seconds']:g} s of motion; rejected: {rej}")
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, default=str))
    return 0 if rep["rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
