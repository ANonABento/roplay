"""Skill factory jobs: create one from a spec file, run / resume it, print its status.

    python scripts/factory/job.py new scripts/factory/example_stack_cups.json [--id stack_cups_try1]
    python scripts/factory/job.py run <job id or folder>              resume to the end or the first stop
    python scripts/factory/job.py run <job> --stage gate              just that stage (re-runs it)
    python scripts/factory/job.py run <job> --impl teacher=pkg.mod:PlannerTeacher   a real stage for this run
    python scripts/factory/job.py status <job> [--json]
    python scripts/factory/job.py list

A job remembers the stages it was last run with (its log): `status`, `list` and a later `run` use them, and
--impl changes one slot from there (e.g. --impl gate=roplay.factory.stubs:StubGate to go back to the stub).
Jobs live under --root, else $ROPLAY_FACTORY_ROOT, else $ROPLAY_DATA/factory, else ~/roplay_data/factory
(roplay/factory/job.py). Exit code: 0 done, 1 failed, 2 needs human demos, 3 not finished.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.factory import Runner, create_job, data_root, list_jobs, load_spec, open_job  # noqa: E402

CODES = {"done": 0, "failed": 1, "needs_human_demos": 2}


def show(s: dict) -> str:
    out = [f"job {s['job_id']}  [{s['state']}]  {s['dir']}",
           f"  request: {s['request']}",
           f"  route:   {s['route']} ({s['route_reason']})"]
    for r in s["stages"]:
        out.append(f"  {r['stage']:<10} {r['state']:<12}{' STUB' if r['stub'] else '     '}  {r['reason'][:110]}")
    if s["stopped_at"]:
        out.append(f"  stopped at {s['stopped_at']}: {s['reason']}")
    if s.get("needs"):
        out.append("  needed:")
        out += [f"    {k}: {v}" for k, v in s["needs"].items()]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="jobs folder (default: see above)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a job from a spec file (.json / .yaml)")
    n.add_argument("spec")
    n.add_argument("--id", default=None)
    r = sub.add_parser("run", help="run / resume a job")
    r.add_argument("job")
    r.add_argument("--stage", default=None, help="run only this stage")
    r.add_argument("--force", action="store_true", help="re-run every stage even if current")
    r.add_argument("--impl", action="append", default=[], metavar="SLOT=module:Class")
    r.add_argument("--json", action="store_true")
    st = sub.add_parser("status", help="print a job's status")
    st.add_argument("job")
    st.add_argument("--impl", action="append", default=[], metavar="SLOT=module:Class")
    st.add_argument("--json", action="store_true")
    sub.add_parser("list", help="list jobs")
    a = ap.parse_args(argv)

    if a.cmd == "new":
        job = create_job(load_spec(a.spec), a.root, a.id)
        print(job.dir)
        return 0
    if a.cmd == "list":
        for p in list_jobs(a.root):
            try:
                s = Runner.for_job(open_job(p)).status()
            except Exception as e:  # noqa: BLE001 -- one job that will not open must not hide the others
                print(f"{p.name:<40} {'unreadable':<18} {type(e).__name__}: {e}")
                continue
            print(f"{s['job_id']:<40} {s['state']:<18} {s['route']:<10} {s['request'][:60]}")
        print(f"({data_root(a.root)})", file=sys.stderr)
        return 0
    impls = dict(x.split("=", 1) for x in a.impl)
    runner = Runner.for_job(open_job(a.job, a.root), impls)
    s = runner.run(only=a.stage, force=a.force) if a.cmd == "run" else runner.status()
    print(json.dumps(s, indent=1) if a.json else show(s))
    return CODES.get(s["state"], 3)


if __name__ == "__main__":
    raise SystemExit(main())
