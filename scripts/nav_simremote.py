#!/usr/bin/env python3
"""Run nav sim bench jobs on a bigger machine and bring the results back (sim2-infra, 12-22).

    python scripts/nav_simremote.py --host spark --jobs /tmp/jobs.json --workers 6 --out out/sim2/spark_run.json
    python scripts/nav_simremote.py --host desktop --jobs /tmp/jobs.json --workers 8 --out out/sim2/desk_run.json
    python scripts/nav_simremote.py --host spark --setup-only           # bundle + checkout + data, no run

What it does: `git bundle` of this branch (HEAD) -> scp -> a checkout at the host's dir (<root>/<tag>/code, re-used:
fetch + reset to the bundle's HEAD), the bench's data (ProcTHOR val + map 4: data/procthor10k, data/robot/nav_1217/map4)
rsynced once, then `nav_simbench.py --jobs ... --workers K --clock lockstep` under nohup (MUJOCO_GL=egl), polled
until done, and its output json copied back. Never pushes; works only in <root>/<tag>/. Prints episodes/hour.

Hosts (HOSTS): spark (the shared GB10, ~/roplay-4d/<tag>, the venv from an earlier round) and desktop (rlwrld-8:
Tailscale SSH, ~/roplay_agents/<tag>, the shared venv). Both are shared: check `uptime` first (`--check`), stay within
the core allowance you were given.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOSTS = {
    "spark": {"ssh": ["ssh", "-i", str(Path.home() / ".ssh/id_ed25519_personal"), "-o", "BatchMode=yes",
                      "-o", "ConnectTimeout=15", "rlwrld-us-spark01@100.126.216.113"],
              "root": "~/roplay-4d", "py": "~/roplay-4d/nav_goto2/venv/bin/python", "max_workers": 6},
    "desktop": {"ssh": ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "rlwrld-us-01@100.88.216.90"],
                "root": "~/roplay_agents", "py": "~/roplay_agents/.venv/bin/python", "max_workers": 4},
}
DATA = ("data/procthor10k", "data/robot/nav_1217/map4")
# (not shipped: the G2 model data/twin/g2 -- its g2.xml carries this Mac's absolute meshdir, and a rebuild needs
# third_party/genie_sim_robot_model. follow_to_table, which loads it, runs on the Mac until a host has the model)


def _ssh(h: dict, cmd: str, check: bool = True, capture: bool = True) -> str:
    r = subprocess.run(h["ssh"] + [cmd], capture_output=capture, text=True, timeout=600)
    if check and r.returncode != 0:
        raise RuntimeError(f"ssh {cmd[:80]!r}: {r.returncode} {r.stderr[-400:]}")
    if "login" in (r.stderr or "").lower() and "http" in (r.stderr or ""):
        raise RuntimeError("the host asks for a login URL (Tailscale auth expired): stop, don't open it")
    return r.stdout


def _scp_args(h: dict):
    ssh = h["ssh"]
    return ["scp", "-q"] + [a for a in ssh[1:-1]], ssh[-1]


def _put(h: dict, local: str, remote: str) -> None:
    scp, host = _scp_args(h)
    subprocess.run(scp + [local, f"{host}:{remote}"], check=True, timeout=600)


def _get(h: dict, remote: str, local: str) -> None:
    scp, host = _scp_args(h)
    subprocess.run(scp + [f"{host}:{remote}", local], check=True, timeout=600)


def setup(h: dict, tag: str) -> str:
    """Bundle HEAD over, check it out at <root>/<tag>/code; data rsynced once. Returns the code dir."""
    base = f"{h['root']}/{tag}"
    code = f"{base}/code"
    bundle = Path("/tmp") / f"{tag}.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "HEAD"], cwd=ROOT, check=True, capture_output=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    _ssh(h, f"mkdir -p {base}")
    _put(h, str(bundle), f"{base}/branch.bundle")
    _ssh(h, f"if [ ! -d {code}/.git ]; then git clone -q {base}/branch.bundle {code}; fi && cd {code} && "
            f"git fetch -q {base}/branch.bundle HEAD && git checkout -q -f -B sim2-run {head} && git log --oneline -1")
    for d in DATA:
        have = _ssh(h, f"[ -n \"$(ls -A {code}/{d} 2>/dev/null)\" ] && echo yes || echo no").strip()  # (non-empty)
        if have != "yes":
            parent = str(Path(d).parent)
            _ssh(h, f"mkdir -p {code}/{parent}")
            src = ROOT / d
            subprocess.run(["rsync", "-aL", "-e", " ".join(shlex.quote(x) for x in h["ssh"][:-1]),
                            f"{src}/", f"{h['ssh'][-1]}:{code}/{d}/"], check=True, timeout=1200)
    return code


def run(h: dict, tag: str, jobs_file: str, workers: int, out: str, label: str, poll_s: float = 20.0,
        extra: str = "") -> dict:
    code = setup(h, tag)
    rjobs = f"{code}/../{label}_jobs.json"
    rout = f"{code}/../{label}_out.json"
    rlog = f"{code}/../{label}.log"
    _put(h, jobs_file, rjobs)
    # (the whole backgrounded group's stdio redirected: a `cd && cmd > log &` list keeps ssh's own fds open and
    # ssh waits for it to end)
    cmd = (f"(cd {code} && MUJOCO_GL=egl PYTHONHASHSEED=0 nohup {h['py']} scripts/nav_simbench.py --jobs {rjobs} "
           f"--workers {workers} --clock lockstep --out {rout} {extra}) < /dev/null > {rlog} 2>&1 & echo started")
    t0 = time.time()
    _ssh(h, f"rm -f {rout}; " + cmd)
    n = len(json.loads(Path(jobs_file).read_text()))
    while True:
        time.sleep(poll_s)
        st = _ssh(h, f"test -f {rout} && echo done || (grep -c '^{{' {rlog} || true)", check=False).strip()
        if st == "done":
            break
        print(f"[remote] {st or 0} rows so far ({time.time() - t0:.0f} s)", flush=True)
        alive = _ssh(h, f"pgrep -f {shlex.quote(rjobs)} >/dev/null && echo up || echo down", check=False).strip()
        if alive == "down" and _ssh(h, f"test -f {rout} && echo done || echo no", check=False).strip() != "done":
            tail = _ssh(h, f"tail -20 {rlog}", check=False)
            raise RuntimeError(f"the remote run ended without its output:\n{tail}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    _get(h, rout, out)
    wall = time.time() - t0
    d = json.loads(Path(out).read_text())
    tp = d.get("throughput", {})
    print(f"[remote] {n} jobs in {wall:.0f} s on {workers} workers: {n * 3600 / wall:.0f} episodes/h end to end "
          f"({tp.get('jobs_per_hour')} /h inside the run; {tp.get('stalls')} clock stalls) -> {out}")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", choices=sorted(HOSTS), default="spark")
    ap.add_argument("--tag", default="sim2-infra")
    ap.add_argument("--jobs", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="run")
    ap.add_argument("--extra", default="", help="more nav_simbench.py flags (e.g. '--repeats 3')")
    ap.add_argument("--setup-only", action="store_true")
    ap.add_argument("--check", action="store_true", help="uptime / cores / free memory on the host, then exit")
    a = ap.parse_args(argv)
    h = HOSTS[a.host]
    if a.check:
        print(_ssh(h, "uptime; nproc; free -g | head -2"))
        return 0
    if a.workers > h["max_workers"]:
        print(f"--workers {a.workers} over {a.host}'s allowance {h['max_workers']}: using {h['max_workers']}")
        a.workers = h["max_workers"]
    if a.setup_only:
        print(setup(h, a.tag))
        return 0
    if not a.jobs or not a.out:
        ap.error("--jobs and --out are needed for a run")
    run(h, a.tag, a.jobs, a.workers, a.out, a.label, extra=a.extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
