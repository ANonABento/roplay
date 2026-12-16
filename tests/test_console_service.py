"""roplay/runtime/g2/console/console.sh with the boot service: control flow against stub systemctl / pgrep / curl
(no Thor needed). The real reboot test is a runbook row (docs/ping_pong_session_1214.md, 12-16 fixes)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REL = "roplay/runtime/g2/console/console.sh"

STUBS = {
    # state: $ST/enabled, $ST/active (unit), $ST/running (server pid); every call logged to $ST/calls
    "systemctl": r'''echo "systemctl $*" >> $ST/calls; [ "$1" = --user ] && shift
case "$1" in
  is-enabled) [ -f $ST/enabled ] ;;
  is-active) [ -f $ST/active ] && { [ "$2" = -q ] || echo active; } || { [ "$2" = -q ] || echo inactive; false; } ;;
  start) touch $ST/active; echo 111 > $ST/running ;;
  stop) rm -f $ST/active $ST/running ;;
  enable) touch $ST/enabled ;;
  disable) rm -f $ST/enabled; [ "$2" = --now ] && rm -f $ST/active $ST/running; true ;;
  show) [ -f $ST/active ] && cat $ST/running || echo 0 ;;
  *) true ;;
esac''',
    "pgrep": r'''[ -f $ST/running ] && cat $ST/running''',
    "pkill": r'''echo "pkill $*" >> $ST/calls; rm -f $ST/running $ST/active''',
    "curl": r'''[ -f $ST/running ]''',
    "setsid": r'''echo "setsid $*" >> $ST/calls; echo 222 > $ST/running''',
    "loginctl": r'''echo yes''',
    "python3": r'''echo "START at start pose 'default'"''',
    "ps": r'''true''',
}


@pytest.fixture
def env(tmp_path):
    home, st, bin_ = tmp_path / "home", tmp_path / "st", tmp_path / "bin"
    for d in (home, st, bin_, tmp_path / "data"):
        d.mkdir()
    (home / "roplay_git").symlink_to(ROOT)
    for name, body in STUBS.items():
        p = bin_ / name
        p.write_text("#!/bin/bash\n" + body + "\n")
        p.chmod(0o755)
    e = {"HOME": str(home), "ST": str(st), "ROPLAY_DATA": str(tmp_path / "data"),
         "PATH": f"{bin_}:/usr/bin:/bin"}

    def run(*args, script=home / "roplay_git" / REL, extra=None):
        r = subprocess.run(["bash", str(script), *args], env={**e, **(extra or {})}, capture_output=True, text=True,
                           timeout=30)
        calls = (st / "calls").read_text() if (st / "calls").exists() else ""
        (st / "calls").write_text("")
        return r, calls

    run.home, run.st = home, st
    return run


def test_without_the_service_a_start_is_by_hand(env):
    r, calls = env("start")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "setsid" in calls and "systemctl --user start" not in calls


def test_install_then_restart_goes_through_the_service(env):
    r, calls = env("install")
    assert r.returncode == 0, r.stdout + r.stderr
    unit = env.home / ".config/systemd/user/roplay-console.service"
    assert unit.read_text() == (ROOT / "roplay/runtime/g2/console/roplay-console.service").read_text()
    assert "systemctl --user enable roplay-console" in calls and "systemctl --user start roplay-console" in calls
    assert "setsid" not in calls
    assert "== 0 FAIL" in r.stdout  # the service test at the end of install
    r, calls = env("restart")
    assert "systemctl --user stop roplay-console" in calls and "systemctl --user start roplay-console" in calls
    assert "setsid" not in calls and "boot service" in r.stdout


def test_extra_args_or_skill_cmd_or_another_copy_start_by_hand(env):
    env("install")
    r, calls = env("restart", "--start-pose", "tidy")
    assert "systemctl --user stop roplay-console" in calls and "setsid" in calls and "hand start" in r.stdout
    r, calls = env("restart", extra={"ROPLAY_SKILL_CMD": "bash x.sh"})
    assert "setsid" in calls
    other = env.home / "roplay_src"
    shutil.copytree(ROOT / "roplay/runtime/g2/console", other / "roplay/runtime/g2/console",
                    ignore=shutil.ignore_patterns("static", "__pycache__"))
    r, calls = env("restart", script=other / REL)
    assert "setsid" in calls and "systemctl --user start" not in calls


def test_service_test_flags_a_hand_started_console(env):
    env("install")
    env("restart", "--start-pose", "tidy")  # hand start: the unit is stopped
    r, _ = env("service-test")
    assert r.returncode != 0 and "FAIL  service" in r.stdout


def test_uninstall_returns_to_hand_starts(env):
    env("install")
    r, calls = env("uninstall")
    assert not (env.home / ".config/systemd/user/roplay-console.service").exists()
    assert "setsid" in calls
