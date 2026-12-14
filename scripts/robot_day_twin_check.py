"""Robot day: is this checkout's twin model ready to plan with? READ-ONLY (never builds anything).

    python scripts/robot_day_twin_check.py                 # this checkout (Mac or the Thor's brain-venv)
    python scripts/robot_day_twin_check.py --repo ~/roplay_git

Checks, one PASS/FAIL line each:
  - g2.xml + g2.xml.source exist and the stamp matches this checkout's source hash
    (roplay.sim.g2_model.source_hash). A stale model makes every twin run try to rebuild, and the
    rebuild needs third_party/genie_sim_robot_model, which a fresh git checkout doesn't have:
    on the Thor that is a hard error (eb6e987). The build lives in data/twin/g2/mj<MuJoCo version>/
    (0746f49); fix: copy that folder from a checkout at the same commit and MuJoCo version (the Mac's
    main venv, 4.0.1 like the Thor's brain-venv), see docs/robot_day_runbook.md step 0.
  - the reach maps (both arms) and the carry pose for this exact model are cached in data/reach.
    Missing ones are rebuilt on first use (minutes on the Thor's 3 cores, mid-rehearsal).

Unlike load_model() this never calls ensure_built(): it only reads. Exit 0 when every line passes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def line(ok: bool, what: str, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail else ""), flush=True)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--profile", default="agibot_g2_omnipicker")
    a = ap.parse_args(argv)
    repo = Path(a.repo).expanduser().resolve()
    sys.path.insert(0, str(repo))
    ok = True

    import mujoco

    from roplay.sim import g2_model

    if Path(g2_model.__file__).resolve().parents[2] != repo:
        return int(not line(False, "imports come from the checked repo", f"roplay from {g2_model.__file__}"))
    out = g2_model.OUT_DIR
    xml, stamp = out / "g2.xml", out / "g2.xml.source"
    want = g2_model.source_hash(a.profile)
    have = stamp.read_text().strip() if stamp.exists() else None
    fresh = xml.exists() and have == want
    ok &= line(xml.exists(), "g2.xml present", str(xml))
    ok &= line(fresh, "g2.xml.source matches this checkout", f"stamp {have} vs code {want}, mujoco {mujoco.__version__}")
    ok &= line((out / "meshes").is_dir(), "twin meshes present", str(out / "meshes"))
    if not fresh:
        line(False, "reach maps / carry pose", "skipped: the model is stale, so its fingerprint can't be known")
        return 1

    from roplay.embodiment.profile import load_profile
    from roplay.motion import reach
    from roplay.runtime.navigation import posture as pz

    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str(out)
    m = spec.compile()
    prof = load_profile(a.profile)
    for arm in prof.arms:
        p = reach.CACHE_DIR / f"{prof.embodiment_id}_{arm}_{reach._fingerprint(m, prof, {})}.npz"
        ok &= line(p.exists(), f"reach map {arm} cached", p.name)
    key = dict(x=pz.CARRY_X, y=pz.CARRY_Y, z=pz.CARRY_Z_DROP, tilt=pz.CARRY_TILT, spin=pz.CARRY_SPIN,
               inside=pz.CARRY_INSIDE, gap=pz.CARRY_SELF_GAP, w=pz.NEUTRAL_W, v=pz.CARRY_VERSION)
    p = reach.CACHE_DIR / f"{prof.embodiment_id}_carry_{reach._fingerprint(m, prof, key)}.json"
    ok &= line(p.exists(), "carry pose cached", p.name)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
