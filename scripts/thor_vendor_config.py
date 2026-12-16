"""The vendor-side tweaks we own on the Thor: show / apply / undo them from the Mac, over ssh (12-16).

    .venv/bin/python scripts/thor_vendor_config.py show            # each tweak: wanted, vendor, live, reboot pending
    .venv/bin/python scripts/thor_vendor_config.py show --cores    # + per-core busy % and vendor RT threads (pick cores)
    .venv/bin/python scripts/thor_vendor_config.py apply [--only gripper_force cpus ...] [--dry-run]
    .venv/bin/python scripts/thor_vendor_config.py undo  [--only ...] [--dry-run]   # back to the vendor values

The record is configs/thor/vendor_overrides.yaml: what each tweak changes (file / unit), the value we want, the
vendor's value, whether it needs a reboot. `apply` writes only entries with `apply: true` (or the ones named with
--only): each change is backed up first (into the file's `backup_dir` on the Thor, with a log line), read back after,
and reported. `undo` writes the recorded vendor value the same way. scripts/preflight.py checks the live values match.

Sudo, only when a file isn't ours or a unit is the system's: the password stays in the Mac Keychain (service
roplay-thor-sudo, account agi) and is piped straight into `sudo -k -S -p ""` on the Thor by the shell; this process
never reads it, prints it or writes it anywhere. -k makes sudo always read it, so it can't leak into the command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = ROOT / "configs" / "thor" / "vendor_overrides.yaml"
KEY = os.environ.get("ROPLAY_KEY", str(Path.home() / ".ssh" / "id_ed25519_personal"))
SUDO_KEYCHAIN = "security find-generic-password -a agi -s roplay-thor-sudo -w"
SUDO = 'sudo -k -S -p ""'
PERSIST_DROPIN = "/etc/systemd/system.control/{unit}.d/60-roplay-AllowedCPUs.conf"
RUNTIME_DROPIN = "/run/systemd/system.control/{unit}.d/50-AllowedCPUs.conf"
# cores we never hand to user.slice (docs/research/pp6_thor_cores.md): 0 takes the CAN interrupts, 2 / 9 / 10 run the
# arm HAL's real-time threads
NEVER_CORES = (0, 2, 9, 10)


# ------------------------------------------------------------------ ssh
class Thor:
    """One place that talks to the Thor. `run` = plain ssh; `sudo` = the Keychain pipe into sudo -S."""

    def __init__(self, host: str, key: str = KEY, dry: bool = False):
        self.host, self.key, self.dry = host, key, dry
        self.ssh = ["ssh", "-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "IdentitiesOnly=yes", host]

    def run(self, cmd: str, stdin: Optional[str] = None, timeout: float = 60) -> subprocess.CompletedProcess:
        return subprocess.run(self.ssh + [cmd], input=stdin, capture_output=True, text=True, timeout=timeout)

    def write(self, cmd: str, stdin: Optional[str] = None, sudo: bool = False, timeout: float = 60) -> Tuple[bool, str]:
        """A command that changes the Thor. --dry-run prints it instead. Returns (ok, output)."""
        if self.dry:
            print(f"    [dry-run] {'sudo ' if sudo else ''}{cmd}" + (f"  (+{len(stdin)} bytes on stdin)" if stdin else ""))
            return True, ""
        if not sudo:
            r = self.run(cmd, stdin=stdin, timeout=timeout)
            return r.returncode == 0, (r.stdout + r.stderr).strip()
        if stdin is not None:
            raise ValueError("sudo commands take no stdin (the password rides it)")
        # the shell pipes the Keychain item into ssh; Python never holds it. `exec </dev/null` inside: nothing the
        # command runs can read past the password line
        remote = f"{SUDO} bash -c {shlex.quote('exec </dev/null; ' + cmd)}"
        line = f"{SUDO_KEYCHAIN} | {' '.join(shlex.quote(a) for a in self.ssh)} {shlex.quote(remote)}"
        r = subprocess.run(["bash", "-c", line], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr).strip()


# ------------------------------------------------------------------ the tracked file
def load_overrides(path: Path = OVERRIDES) -> dict:
    d = yaml.safe_load(path.read_text())
    for name, o in d["overrides"].items():
        if o.get("kind") not in KINDS:
            raise ValueError(f"{path}: {name}: unknown kind {o.get('kind')!r}")
    return d


# ------------------------------------------------------------------ yaml key lines (pure, tested)
def yaml_scalar(v: Any) -> str:
    """How a wanted value is written into a vendor yaml line (their style: lowercase bools, flow lists)."""
    return yaml.safe_dump(v, default_flow_style=True, width=1 << 16).strip().removesuffix("...").strip()


def key_line_re(key: str) -> re.Pattern:
    return re.compile(rf"^({re.escape(key)}:[ \t]*)([^#\n]*?)([ \t]*#.*)?$", re.M)


def read_yaml_keys(text: str, keys) -> Dict[str, Any]:
    """The top-level `key: value` lines' values (None if absent). Line-level, like the edit."""
    out = {}
    for k in keys:
        m = key_line_re(k).search(text)
        out[k] = yaml.safe_load(m.group(2)) if m and m.group(2).strip() else None
    return out


def set_yaml_keys(text: str, values: Dict[str, Any]) -> str:
    """Rewrite only those lines, keeping everything else byte for byte (comments, order, the vendor's notes). A key
    that isn't there is appended."""
    for k, v in values.items():
        rx = key_line_re(k)
        if rx.search(text):
            text = rx.sub(lambda m: m.group(1) + yaml_scalar(v) + (m.group(3) or ""), text, count=1)
        else:
            text = text + ("" if text.endswith("\n") or not text else "\n") + f"{k}: {yaml_scalar(v)}\n"
    return text


def cpu_list(s: Optional[str]) -> List[int]:
    """'7-8,11-13' -> [7, 8, 11, 12, 13] (systemd's and the kernel's notation; also space-separated)."""
    out = set()
    for part in re.split(r"[,\s]+", (s or "").strip()):
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


# ------------------------------------------------------------------ read the Thor (one ssh, read-only)
# Runs with the Thor's system python3; prints one JSON object. Touches nothing.
READ_PY = r'''
import glob, json, os, re, subprocess, sys
spec = json.loads(sys.argv[1])
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return ""
btime = next((int(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime")), 0)
out = {"btime": btime, "now": int(__import__("time").time()), "items": {}}
for name, o in spec.items():
    k = o["kind"]; r = {}
    if k == "yaml_keys":
        r["files"] = {}
        for f in o["files"]:
            p = os.path.expanduser(f); e = {"path": p}
            if os.path.isfile(p):
                st = os.stat(p)
                e.update(text=open(p, errors="replace").read(), mtime=int(st.st_mtime), uid=st.st_uid,
                         writable=os.access(p, os.W_OK), backups=sorted(glob.glob(p + ".bak*")))
            r["files"][f] = e
    elif k == "slice_cpus":
        u = o["unit"]
        r["allowed"] = sh(f"systemctl show {u} -p AllowedCPUs --value")
        r["effective"] = sh(f"systemctl show {u} -p EffectiveCPUs --value")
        for tag, pat in (("persist", o["persist_path"]), ("runtime", o["runtime_path"])):
            r[tag] = open(pat).read() if os.path.isfile(pat) else None
        r["self_allowed"] = next((l.split(":", 1)[1].strip() for l in open("/proc/self/status")
                                  if l.startswith("Cpus_allowed_list")), "")
    elif k == "stop_process_unit":
        pids = [int(x) for x in sh(f"pgrep -x {o['process']}").split()]
        procs = []
        for pid in pids:
            try: cg = open(f"/proc/{pid}/cgroup").read().strip().split("::", 1)[-1]
            except OSError: continue
            unit = next((c for c in reversed(cg.split("/")) if c.endswith(".service")), None)
            mates = []
            try:
                for q in open(f"/sys/fs/cgroup{cg}/cgroup.procs").read().split():
                    try: mates.append(open(f"/proc/{q}/comm").read().strip())
                    except OSError: pass
            except OSError: pass
            procs.append({"pid": pid, "cgroup": cg, "unit": unit, "user": "/user@" in cg, "mates": mates})
        r["procs"] = procs
        bd = os.path.expanduser(o["backup_dir"])
        sf = os.path.join(bd, name + ".stopped_unit")
        r["stopped"] = open(sf).read().strip() if os.path.isfile(sf) else None
    out["items"][name] = r
print(json.dumps(out))
'''


def read_spec(ov: dict) -> dict:
    spec = {}
    for name, o in ov["overrides"].items():
        s = dict(o)
        if o["kind"] == "slice_cpus":
            s["persist_path"] = PERSIST_DROPIN.format(unit=o["unit"])
            s["runtime_path"] = RUNTIME_DROPIN.format(unit=o["unit"])
        s["backup_dir"] = ov["backup_dir"]
        spec[name] = s
    return spec


def read_live(thor: Thor, ov: dict) -> dict:
    r = thor.run(f"python3 - {shlex.quote(json.dumps(read_spec(ov)))}", stdin=READ_PY, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"reading the Thor failed (rc {r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}")
    return json.loads(r.stdout)


# ------------------------------------------------------------------ judge (pure, tested)
def judge(name: str, o: dict, live: dict) -> dict:
    """One tweak: state 'want' (ours in force), 'vendor' (the shipped value), 'mixed' / 'other' / 'missing', plus
    'pending_reboot' (written after the last boot, on a reboot: true tweak) and a one-line detail."""
    item = live["items"].get(name, {})
    k = o["kind"]
    res = {"name": name, "kind": k, "apply": bool(o.get("apply")), "reboot": bool(o.get("reboot")),
           "pending_reboot": False, "detail": ""}
    if k == "yaml_keys":
        keys = list(o["want"])
        states, parts = [], []
        for f in o["files"]:
            e = item.get("files", {}).get(f, {})
            if "text" not in e:
                states.append("missing"); parts.append(f"{f}: MISSING"); continue
            vals = read_yaml_keys(e["text"], keys)
            st = "want" if vals == o["want"] else "vendor" if vals == o["vendor"] else "other"
            states.append(st)
            if st == "want" and o.get("reboot") and e.get("mtime", 0) > live.get("btime", 0):
                res["pending_reboot"] = True
            parts.append(f"{f.split('/app/')[-1]}: " + ", ".join(f"{kk}={yaml_scalar(v)}" for kk, v in vals.items()))
        res["state"] = states[0] if len(set(states)) == 1 else "mixed"
        res["detail"] = "; ".join(parts)
        res["per_file"] = dict(zip(o["files"], states))
    elif k == "slice_cpus":
        eff = cpu_list(item.get("effective"))
        res["live"] = item.get("effective", "")
        res["state"] = ("want" if eff == cpu_list(o["want"]) else "vendor" if eff == cpu_list(o["vendor"])
                        else "other")
        res["persist_dropin"] = item.get("persist") is not None
        res["detail"] = (f"{o['unit']} EffectiveCPUs {item.get('effective') or '?'} (AllowedCPUs "
                         f"{item.get('allowed') or '?'}); an ssh shell may run on {item.get('self_allowed') or '?'}"
                         + ("; our persistent drop-in is present" if res["persist_dropin"] else ""))
    elif k == "stop_process_unit":
        procs = item.get("procs", [])
        res["state"] = "want" if not procs else "vendor"
        units = sorted({p["unit"] or "no unit" for p in procs})
        res["detail"] = (f"{o['process']}: " + (f"{len(procs)} running ({', '.join(units)})" if procs else "not running")
                         + (f"; we stopped {item['stopped']}" if item.get("stopped") else ""))
    return res


def verdict(j: dict) -> Tuple[str, str]:
    """PASS / WARN / FAIL for the preflight: an applied tweak must be in force; an unapplied one must be the vendor's."""
    if j["apply"]:
        if j["state"] != "want":
            return "FAIL", f"{j['name']}: tracked as applied but live is '{j['state']}' ({j['detail']}): " \
                           f"scripts/thor_vendor_config.py apply --only {j['name']}"
        if j["pending_reboot"]:
            return "WARN", f"{j['name']}: written since the last boot, in force only after a reboot ({j['detail']})"
        return "PASS", f"{j['name']}: in force ({j['detail']})"
    if j["state"] in ("vendor",):
        return "PASS", f"{j['name']}: vendor value, as tracked ({j['detail']})"
    if j["kind"] == "stop_process_unit":  # not tracked as stopped, but not running: fine for play, say it
        return "WARN", f"{j['name']}: not running, though not tracked as stopped ({j['detail']})"
    return "WARN", f"{j['name']}: live is '{j['state']}' but the tracked file says not applied ({j['detail']}): " \
                   f"undo it, or set apply: true in configs/thor/vendor_overrides.yaml"


# ------------------------------------------------------------------ apply / undo per kind
def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def log_line(thor: Thor, ov: dict, msg: str) -> None:
    bd = ov["backup_dir"]
    thor.write(f"mkdir -p {bd} && echo {shlex.quote(time.strftime('%F %T') + ' ' + msg)} >> {bd}/log.txt")


def do_yaml_keys(thor: Thor, ov: dict, name: str, o: dict, live: dict, target: str) -> bool:
    values = o[target]
    bd, ok_all = f"{ov['backup_dir']}/{stamp()}_{name}", True
    for f in o["files"]:
        e = live["items"][name]["files"].get(f, {})
        if "text" not in e:
            print(f"  FAIL  {f}: missing on the Thor"); ok_all = False; continue
        if read_yaml_keys(e["text"], values) == values:
            print(f"  ok    {f}: already {target}"); continue
        new = set_yaml_keys(e["text"], values)
        p, flat = e["path"], e["path"].strip("/").replace("/", "__")
        ok, out = thor.write(f"mkdir -p {bd} && cp --preserve=mode,timestamps {shlex.quote(p)} {bd}/{flat} && cat > {bd}/{flat}.new", stdin=new)
        if not ok:
            print(f"  FAIL  {f}: backup / staging failed: {out[-200:]}"); ok_all = False; continue
        # cp onto the existing file keeps its owner and mode
        ok, out = thor.write(f"cp {bd}/{flat}.new {shlex.quote(p)}", sudo=not e.get("writable", False))
        if not ok:
            print(f"  FAIL  {f}: write failed{' (sudo)' if not e.get('writable') else ''}: {out[-200:]}"); ok_all = False
            continue
        if not thor.dry:
            back = thor.run(f"cat {shlex.quote(p)}").stdout
            if read_yaml_keys(back, values) != values:
                print(f"  FAIL  {f}: read-back {read_yaml_keys(back, values)} != {values}"); ok_all = False; continue
        log_line(thor, ov, f"{name} {target} {p} (backup {bd}/{flat})")
        print(f"  done  {f} -> {target} {values} (backup {bd}/{flat})")
    if ok_all and o.get("reboot"):
        print(f"  NOTE  {name} is read at start: in force after the next reboot")
    return ok_all


def do_slice_cpus(thor: Thor, ov: dict, name: str, o: dict, live: dict, target: str) -> bool:
    u, want = o["unit"], o[target]
    item = live["items"][name]
    bd = ov["backup_dir"]
    pers = PERSIST_DROPIN.format(unit=u)
    before = f"{stamp()} {u} AllowedCPUs={item.get('allowed')} EffectiveCPUs={item.get('effective')}"
    thor.write(f"mkdir -p {bd} && echo {shlex.quote(before)} >> {bd}/{name}.before")  # the value we found
    if target == "want":
        bad = sorted(set(cpu_list(want)) & set(NEVER_CORES))
        if bad:
            print(f"  FAIL  {want} includes cores {bad}: never ours (CAN interrupts / the arm HAL)"); return False
        if o.get("persist"):
            body = f"[Slice]\nAllowedCPUs=\nAllowedCPUs={want}\n"
            ok, out = thor.write(f"cat > {bd}/{name}.dropin", stdin=body)
            ok = ok and thor.write(f"mkdir -p {os.path.dirname(pers)} && cp {bd}/{name}.dropin {pers} && "
                                   f"systemctl daemon-reload", sudo=True)[0]
        else:
            ok, out = thor.write(f"systemctl set-property --runtime {u} AllowedCPUs={want}", sudo=True)
    else:  # undo: drop our persistent file (if any), then put the vendor's runtime value back
        cmd = (f"rm -f {pers} && systemctl daemon-reload && " if item.get("persist") is not None else "")
        ok, out = thor.write(cmd + f"systemctl set-property --runtime {u} AllowedCPUs={want}", sudo=True)
    if not ok:
        print(f"  FAIL  {u} AllowedCPUs={want}: {out[-200:] if not thor.dry else ''}"); return False
    if not thor.dry:
        eff = thor.run(f"systemctl show {u} -p EffectiveCPUs --value").stdout.strip()
        if cpu_list(eff) != cpu_list(want):
            print(f"  FAIL  read-back EffectiveCPUs {eff!r} != {want}"); return False
        print(f"  done  {u} EffectiveCPUs {eff} ({'persistent drop-in' if o.get('persist') and target == 'want' else 'this boot'})")
        print("  NOTE  re-check in a minute (perfguard may re-apply its 11-13): thor_vendor_config.py show")
    log_line(thor, ov, f"{name} {target} {u} AllowedCPUs={want}")
    return True


def do_stop_process_unit(thor: Thor, ov: dict, name: str, o: dict, live: dict, target: str) -> bool:
    item, bd = live["items"][name], ov["backup_dir"]
    if target == "want":
        procs = item.get("procs", [])
        if not procs:
            print(f"  ok    {o['process']} not running"); return True
        units = {(p["unit"], p["user"]) for p in procs}
        if len(units) != 1 or None in {u for u, _ in units}:
            print(f"  FAIL  {o['process']} is not one systemd service ({units}): refusing (stopping a shared unit "
                  "would stop more than the recorder)"); return False
        (unit, user), = units
        others = sorted({m for p in procs for m in p["mates"] if m != o["process"]})
        if others:
            print(f"  FAIL  {unit} also runs {others}: refusing (it would stop those too)"); return False
        ok, out = thor.write(f"mkdir -p {bd} && echo {'--user ' if user else ''}{unit} > {bd}/{name}.stopped_unit")
        ok = ok and thor.write(f"systemctl {'--user ' if user else ''}stop {unit}", sudo=not user)[0]
        label = unit
    else:
        rec = item.get("stopped")
        if not rec:
            print(f"  ok    nothing recorded as stopped ({o['process']} comes back at the next boot anyway)"); return True
        user = rec.startswith("--user ")
        ok, out = thor.write(f"systemctl {rec.replace('--user ', '--user start ') if user else 'start ' + rec}",
                             sudo=not user)
        ok = ok and thor.write(f"rm -f {bd}/{name}.stopped_unit")[0]
        label = rec
    if not ok:
        print(f"  FAIL  {label}: {out[-200:] if not thor.dry else ''}"); return False
    if not thor.dry:
        n = len(thor.run(f"pgrep -x {o['process']}").stdout.split())
        good = (n == 0) == (target == "want")
        print(f"  {'done' if good else 'FAIL'}  {label}: {o['process']} {n} running")
        if not good:
            return False
    log_line(thor, ov, f"{name} {target} {label}")
    return True


KINDS: Dict[str, Callable] = {"yaml_keys": do_yaml_keys, "slice_cpus": do_slice_cpus,
                              "stop_process_unit": do_stop_process_unit}


# ------------------------------------------------------------------ cores check (read-only)
CORES_SH = r'''
a=$(grep '^cpu[0-9]' /proc/stat); sleep 2; b=$(grep '^cpu[0-9]' /proc/stat)
paste <(echo "$a") <(echo "$b") | awk '{n=(NF)/2; t1=0;t2=0; for(i=2;i<=n;i++){t1+=$i}; for(i=n+2;i<=NF;i++){t2+=$i};
  i1=$5+$6; i2=$(n+5)+$(n+6); printf "busy %s %.0f\n", substr($1,4), 100*(1-(i2-i1)/((t2-t1)>0?(t2-t1):1))}'
ps -eLo psr,cls,rtprio,comm --no-headers | awk '$2=="FF"||$2=="RR" {print "rt", $1, $4}' | sort | uniq -c | awk '{print $2, $3, $4, $1}'
'''


def show_cores(thor: Thor) -> None:
    r = thor.run(CORES_SH, timeout=30)
    busy, rt = {}, {}
    for line in r.stdout.splitlines():
        p = line.split()
        if p[0] == "busy":
            busy[int(p[1])] = int(p[2])
        elif p[0] == "rt":
            rt.setdefault(int(p[1]), []).append(f"{p[2]}x{p[3]}")
    print("== cores (2 s busy %, vendor real-time threads)")
    for c in sorted(busy):
        tag = "never (CAN / arm HAL)" if c in NEVER_CORES else "ours now" if c in (11, 12, 13) else ""
        print(f"  core {c:2d}  {busy[c]:3d} %  {tag:22s} {' '.join(rt.get(c, []))[:90]}")
    cand = sorted((busy[c], c) for c in busy if c not in NEVER_CORES and c not in (11, 12, 13) and c not in rt)
    if cand:
        pick = sorted(c for _, c in cand[:2])
        print(f"  candidates (lowest busy, no RT thread): {pick} -> want: \"{','.join(map(str, pick))},11-13\"")


# ------------------------------------------------------------------ CLI
def selected(ov: dict, only: Optional[List[str]], default: Callable[[str, dict], bool]) -> List[str]:
    names = list(ov["overrides"])
    if only:
        bad = [n for n in only if n not in names]
        if bad:
            raise SystemExit(f"unknown override(s) {bad}; known: {names}")
        return only
    return [n for n in names if default(n, ov["overrides"][n])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["show", "apply", "undo"])
    ap.add_argument("--only", nargs="+", help="these overrides only (default: apply = apply: true; undo = every one "
                                              "not at the vendor value)")
    ap.add_argument("--dry-run", action="store_true", help="print what would change; change nothing")
    ap.add_argument("--json", action="store_true", help="show: one JSON object (what preflight.py reads)")
    ap.add_argument("--cores", action="store_true", help="show: + per-core busy %% and RT threads")
    ap.add_argument("--file", default=str(OVERRIDES))
    ap.add_argument("--thor", default=os.environ.get("ROPLAY_THOR"))
    a = ap.parse_args(argv)
    ov = load_overrides(Path(a.file))
    thor = Thor(a.thor or ov["thor"], dry=a.dry_run)
    live = read_live(thor, ov)
    js = {n: judge(n, o, live) for n, o in ov["overrides"].items()}
    if a.cmd == "show":
        if a.json:
            print(json.dumps(js, indent=1)); return 0
        up = time.strftime("%F %T", time.localtime(live["btime"]))
        print(f"== {thor.host} vendor overrides ({a.file}); booted {up}")
        for n, j in js.items():
            v, line = verdict(j)
            print(f"{v:<4}  [{'applied' if j['apply'] else 'not applied'}] {line}")
        if a.cores:
            show_cores(thor)
        return 0
    if a.cmd == "apply":
        names = selected(ov, a.only, lambda n, o: bool(o.get("apply")))
        if a.only:
            off = [n for n in names if not ov["overrides"][n].get("apply")]
            if off:
                print(f"note: {off} are `apply: false` in the tracked file: set apply: true there too, or the "
                      "preflight will WARN that live differs from the record")
    else:
        names = selected(ov, a.only, lambda n, o: js[n]["state"] != "vendor")
    target = "want" if a.cmd == "apply" else "vendor"
    if not names:
        print(f"nothing to {a.cmd}"); return 0
    ok = True
    for n in names:
        o = ov["overrides"][n]
        print(f"== {a.cmd} {n} ({o['kind']}){' [dry-run]' if a.dry_run else ''}")
        ok = KINDS[o["kind"]](thor, ov, n, o, live, target) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
