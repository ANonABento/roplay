"""One voice log per session, kept (roplay/runtime/g2/voice/session_log.sh, sourced by live.sh): a
failed session's log and crash output survive the next start; live.log / live.out link to the
current session's (the console tails live.log and reads live.out for a crash line)."""

import os
import subprocess
from pathlib import Path

SH = Path(__file__).resolve().parents[1] / "roplay" / "runtime" / "g2" / "voice" / "session_log.sh"


def _new(log: Path, keep: int = 30):
    r = subprocess.run(["bash", "-c", f'source "{SH}"; new_session_log "$1" "$2"', "x", str(log), str(keep)],
                       capture_output=True, text=True, check=True)
    slog, sout = r.stdout.split()
    return Path(slog), Path(sout)


def test_each_session_keeps_its_own_log_and_output(tmp_path):
    log, out = tmp_path / "live.log", tmp_path / "live.out"
    log.write_text("old session line\n")  # the old layout: plain files, overwritten at each start
    out.write_text("Traceback ...\nRuntimeError: the old crash\n")
    s1, o1 = _new(log)
    assert log.is_symlink() and os.path.realpath(log) == str(s1.resolve())
    assert out.is_symlink() and os.path.realpath(out) == str(o1.resolve())
    kept = sorted(p.name for p in (tmp_path / "logs").iterdir())
    assert any(n.endswith(".log") and (tmp_path / "logs" / n).read_text() == "old session line\n" for n in kept)
    assert any(n.endswith(".out") and "the old crash" in (tmp_path / "logs" / n).read_text() for n in kept)
    with open(log, "a") as f:  # the session writes through the link (the voice gets the real path)
        f.write("session 1\n")
    s1.with_suffix(".out").write_text("RuntimeError: session 1 failed\n")
    s2, o2 = _new(log)
    assert s2 != s1 and s1.read_text() == "session 1\n" and "session 1 failed" in o1.read_text()  # kept
    assert os.path.realpath(log) == str(s2.resolve()) and s2.read_text() == ""
    assert os.path.realpath(str(log) + ".prev") == str(s1.resolve())


def test_only_the_newest_sessions_are_kept(tmp_path):
    log, logs = tmp_path / "live.log", tmp_path / "logs"
    logs.mkdir()
    for i in range(3):  # three older sessions, one rotated once
        (logs / f"live_2026120{i + 1}_100000.log").write_text("x")
        (logs / f"live_2026120{i + 1}_100000.out").write_text("x")
    (logs / "live_20261201_100000.log.1").write_text("x")
    s, o = _new(log, keep=2)
    assert sorted(p.name for p in logs.glob("live_*.log")) == ["live_20261203_100000.log", s.name]
    assert not (logs / "live_20261201_100000.log.1").exists() and not (logs / "live_20261201_100000.out").exists()
    assert (logs / "live_20261203_100000.out").exists() and o.exists()
