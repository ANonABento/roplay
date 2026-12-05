"""The skill-fixing loop with the proposer and the twin on different machines.

The Claude Code CLI (logged in on this machine, no API key) writes one proposal per gate round; the
twin scores it on the GPU box over ssh (`python -m roplay.vid2sim.proposer ... --state`), where the
regression cache and the fixed code state live. Per round: proposal wall time, CLI usage and cost,
gate result. Results go to --out as JSON lines.

  python scripts/vid2sim/cli_loop_remote.py configs/skill_drafts/dexycb/pick_mug_video_perception.json \
      --mesh ycb_mug --tag mug_cli --max-calls 4 --out /tmp/mug_cli.jsonl
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from roplay.storage.schemas import SkillPackage
from roplay.vid2sim.proposer import CLIProposer

SSH = ["ssh", "-i", str(Path.home() / ".ssh/id_ed25519_personal"), "-o", "IdentitiesOnly=yes"]


def remote_step(a, try_path: str = "") -> dict:
    cmd = (f"cd {a.repo} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. "
           f"{a.py} -m roplay.vid2sim.proposer {shlex.quote(a.package)} --state out/loop_{a.tag}.json"
           f" --seeds {a.seeds} --jobs {a.jobs}" + (f" --mesh {a.mesh}" if a.mesh else "")
           + (" --edit-drop" if a.edit_drop else "") + (f" --try {try_path}" if try_path else ""))
    r = subprocess.run(SSH + [a.host, cmd], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="path in the remote repo copy")
    ap.add_argument("--mesh", default="")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--edit-drop", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-calls", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--host", default="rlwrld-us-05@100.77.176.79")
    ap.add_argument("--repo", default="~/Workspace/roplay_v2s/repo_37ad593")
    ap.add_argument("--py", default="~/roplay_a3_env/venv/bin/python")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    outf = Path(a.out)

    def log(**r):
        with outf.open("a") as f:
            f.write(json.dumps(r, default=str) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k not in ("tokens",)}, default=str)[:400], flush=True)

    t0 = time.time()
    st = remote_step(a)
    log(round=-1, code_state=st["code_state"], shape_only=st["shape_only"], start=st["current"], score_s=round(time.time() - t0))
    prop = CLIProposer(model=a.model, max_calls=a.max_calls)
    for rnd in range(a.max_calls):
        prop.drop = SkillPackage.model_validate(st["drop"]) if st["drop"] else None
        ps = prop.propose(SkillPackage.model_validate(st["pick"]), st["diagnosis"], st["history"])
        if not ps:
            break
        p = ps[0]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(p, f, default=str)
        remote = f"out/prop_{a.tag}_{rnd}.json"
        subprocess.run(["scp", "-q"] + SSH[1:] + [f.name, f"{a.host}:{a.repo.replace('~/', '')}/{remote}"], check=True)
        ts = time.time()
        st = remote_step(a, remote)
        log(round=rnd, reason=p["reason"], edits=p["edits"], call_s=p.get("call_s"), cost_usd=p.get("cost_usd"),
            tokens=p.get("tokens"), num_turns=p.get("num_turns"), result=st.get("result"), score_s=round(time.time() - ts),
            current=st["current"])
    log(round="done", versions=st["versions"], wall_s=round(time.time() - t0), calls=prop.calls,
        final_pick=st["pick"], final_drop=st["drop"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
