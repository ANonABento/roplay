"""scripts/robot_day_deploy_check.py: the deploy dry run builds the package and diffs it, touching nothing remote."""

import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_deploy_dry_run_builds_the_package_and_diffs(tmp_path, capsys):
    import robot_day_deploy_check as dc

    rc = dc.main(["--thor-head", "HEAD", "--out", str(tmp_path), "--no-imports"])
    out = capsys.readouterr().out
    assert rc == 0, out
    tars = list(tmp_path.glob("deploy_*.tar"))
    assert len(tars) == 1
    with tarfile.open(tars[0]) as t:
        names = t.getnames()
    assert any(n.startswith("roplay/runtime/g2/") for n in names) and any(n.startswith("configs/") for n in names)
    assert "0 commits" in out and "twin model stamp inputs unchanged" in out and "the Thor not contacted" in out


def test_lock_names_are_normalised():
    import robot_day_deploy_check as dc

    got = dc.lock_dists(ROOT / "configs" / "thor" / "brain-venv.lock.txt")
    assert {"mujoco", "mink", "numpy", "pydantic-core"} <= got
    assert not any(n.startswith("#") for n in got)
