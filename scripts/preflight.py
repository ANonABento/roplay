"""Session preflight, from the Mac (12-16): one page of PASS / WARN / FAIL before a robot session. Read-only.

    .venv/bin/python scripts/preflight.py               # all checks (~10 s: two ssh reads + one GDK read)
    .venv/bin/python scripts/preflight.py --pingpong    # also expects ping pong mode (voice + Edge-LLM off)
    .venv/bin/python scripts/preflight.py --no-gdk      # skip the GDK read (battery, charger, grippers, health)

Checks: ssh; the Thor's ~/roplay_git == the Mac's g2-runtime head (else the deploy recipe); numba in the robot venv;
the console up (and under its boot service); Edge-LLM up, or off in ping pong mode; the vendor overrides match
configs/thor/vendor_overrides.yaml (scripts/thor_vendor_config.py); our cores and their load; the motion gate; the
start pose saved; disk; tailscale (info); the ping pong pieces (the stereo calibration, the latest setup session);
from the GDK: battery, charger, the grippers, robot health.

Nothing here writes on the Thor, moves the robot, starts or stops anything or touches the gate. No sudo. Exit 0 when
nothing FAILs. The longer robot-day check (venv imports, twin model, cameras) stays scripts/robot_day_preflight.sh.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thor_vendor_config as tvc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THOR_SRC = "~/roplay_git"
DATA = "/data/roplay"
CONSOLE_PORT = 8790
# 12-15, idle robot: the vendor's processes take ~0.9 of a core on 11-13 (~30 % of the three); above this mean
# something of ours (or a stray) is already eating the cores play needs
CORES_BUSY_WARN_PCT = 50
DISK_MIN_GB = {"/": 3, "/data": 50}           # as scripts/robot_day_preflight.sh
SETUP_MAX_AGE_H = 12                          # setup is per placement: older than a session, the robot was moved
BATTERY_WARN_PCT = 40                         # as robot_day_preflight.sh (charge before a long session)
# the paddle grip (runbook 12-15): closed to -0.07 holds at the drive's full effort ~22; a target just past contact
# relaxes to ~7 and the paddle wiggles. Between the two: squeezing or not
GRIP_CLOSED_POS = -0.2                        # rad; more open than this = no paddle in the hand (fully open -0.785)
GRIP_SQUEEZE_EFFORT = 15.0
Line = Tuple[str, str]

# one ssh, read-only: key=value lines
REMOTE_SH = r'''
SRC=$1 BRANCH=$2 D=$3 PORT=$4; eval SRC="$SRC"
export GIT_OPTIONAL_LOCKS=0
kv() { printf '%s=%s\n' "$1" "$(echo "$2" | head -1)"; }
kv host "$(hostname)"; kv uptime "$(uptime -p 2>/dev/null)"
kv code_head "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)"
kv code_branch "$(git -C "$SRC" rev-parse --abbrev-ref HEAD 2>/dev/null)"
kv code_dirty "$(git -C "$SRC" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
kv bare_head "$(git -C $D/roplay.git rev-parse "refs/heads/$BRANCH" 2>/dev/null)"
kv numba "$(cd /tmp && timeout 60 nice -n 19 $D/venv/bin/python -c 'import numba; print(numba.__version__)' 2>/dev/null)"
kv console_pid "$(pgrep -f 'python -m roplay\.runtime\.g2\.console\.server' | head -1)"
kv console_http "$(env -u LD_LIBRARY_PATH curl -s -o /dev/null -w '%{http_code}' --max-time 3 127.0.0.1:$PORT/)"
kv console_unit_enabled "$(systemctl --user is-enabled roplay-console 2>/dev/null)"
kv console_unit_active "$(systemctl --user is-active roplay-console 2>/dev/null)"
kv console_unit_pid "$(systemctl --user show -p MainPID --value roplay-console 2>/dev/null)"
kv linger "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)"
kv edgellm_active "$(systemctl --user is-active roplay-edgellm 2>/dev/null)"
kv edgellm_http "$(env -u LD_LIBRARY_PATH curl -s --max-time 5 127.0.0.1:18090/v1/models | grep -c '"id"')"
PPM="$SRC/roplay/runtime/g2/pingpong_mode.sh"; [ -f "$PPM" ] && kv pingpong_script "$PPM" || kv pingpong_script ""
if [ -f $D/pingpong_mode.state ]; then kv pingpong_mode on; kv pingpong_stopped "$(xargs < $D/pingpong_mode.state)"
  bt=$(awk '/^btime/ {print $2}' /proc/stat); [ "$(stat -c %Y $D/pingpong_mode.state)" -lt "$bt" ] && kv pingpong_stale 1
else kv pingpong_mode off; fi
kv gate "$(python3 "$SRC/roplay/runtime/g2/motion_gate.py" status 2>&1 | tail -1)"
kv start_pose "$(python3 -c "import json; print(json.load(open('$D/console.json')).get('start_pose') or 'default')" 2>/dev/null || echo default)"
kv poses "$(python3 -c "import json; print(' '.join(json.load(open('$D/poses.json'))))" 2>/dev/null)"
kv disk_root_gb "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)"
kv disk_data_gb "$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)"
kv allowed "$(systemctl show user.slice -p AllowedCPUs --value 2>/dev/null)"
kv effective "$(systemctl show user.slice -p EffectiveCPUs --value 2>/dev/null)"
a=$(grep -E '^cpu(11|12|13) ' /proc/stat); sleep 1; b=$(grep -E '^cpu(11|12|13) ' /proc/stat)
paste -d' ' <(echo "$a") <(echo "$b") | awk '{t1=0;t2=0; for(i=2;i<=11;i++)t1+=$i; for(i=13;i<=22;i++)t2+=$i;
  printf "busy_%s=%.0f\n", substr($1,4), 100*(1-(($16+$17)-($5+$6))/((t2-t1)>0?(t2-t1):1))}'
kv tailscale "$(command -v tailscale >/dev/null && tailscale status --peers=false 2>/dev/null | head -1)"
age() { [ -n "$1" ] && echo $(( ($(date +%s) - $(stat -c %Y "$1")) / 3600 )); }
c=$(ls -t $D/ping_pong/*_check/stereo_calib.json 2>/dev/null | head -1); kv stereo_calib "$c"; kv stereo_calib_age_h "$(age "$c")"
s=$(ls -t $D/ping_pong/*_setup/session_cal.json 2>/dev/null | head -1); kv setup_session "$s"; kv setup_session_age_h "$(age "$s")"
'''

# the GDK read (system python3 + the vendor env, as home.py does): battery, charger, grippers, health. ~5 s
GDK_SH = r'''
SRC=$1; eval SRC="$SRC"
source ~/app/env.sh ~/app >/dev/null 2>&1; cd "$SRC/roplay/runtime/g2" || exit 3
timeout 40 nice -n 10 python3 - <<'PY'
from g2common import gdk, health
def kv(k, v): print(f"{k}={v}", flush=True)
with gdk() as g:
    robot = g.Robot()
    kv("health", "; ".join(health(robot))[:300])
    p = robot.get_chassis_power_state()
    bats = [x for x in getattr(p, "battery_states", ()) if hasattr(x, "battery_soc")]
    if bats:
        kv("battery", round(sum(x.battery_soc for x in bats) / len(bats)))
    kv("plug", int(getattr(p, "charge_plug_insert_state", -1)))
    es = robot.get_end_state()
    for side in ("left", "right"):
        try:
            e = es[f"{side}_end_state"]["end_states"][0]
            kv(f"{side}_pos", f"{e['position']:.3f}"); kv(f"{side}_effort", f"{e['effort']:.1f}")
            kv(f"{side}_err", e["err_code"])
        except Exception as ex:
            kv(f"{side}_err", f"no reading: {ex!r}"[:80])
PY
'''


def parse_kv(text: str) -> Dict[str, str]:
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() and " " not in k:
            out[k.strip()] = v.strip()
    return out


def _num(s: Optional[str]) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def deploy_recipe(thor: str, branch: str) -> str:
    return (f"deploy: GIT_SSH_COMMAND=\"ssh -i ~/.ssh/id_ed25519_personal\" git push {thor}:{DATA}/roplay.git {branch}; "
            f"ssh {thor} 'git -C {THOR_SRC} pull --ff-only'; then scripts/console.sh up (the console loads the new code)")


def evaluate(r: Dict[str, str], mac_head: str, branch: str = "g2-runtime", thor: str = "agi@10.42.1.101",
             pingpong: bool = False, gdk: Optional[Dict[str, str]] = None) -> List[Line]:
    """The page, from the remote key=values (pure: tested without a robot)."""
    L: List[Line] = []
    say = lambda s, t: L.append((s, t))  # noqa: E731
    say("INFO", f"Thor {r.get('host', '?')}, {r.get('uptime', '?')}")
    # -- code
    h = r.get("code_head", "")
    if not h:
        say("FAIL", f"no git checkout at {THOR_SRC}")
    elif h == mac_head:
        say("PASS", f"Thor code = Mac {branch} ({h[:9]})")
    else:
        say("FAIL", f"Thor code {h[:9]} != Mac {branch} {mac_head[:9]}: {deploy_recipe(thor, branch)}")
    if h and r.get("code_branch") != branch:
        say("FAIL", f"{THOR_SRC} is on branch {r.get('code_branch')}, expected {branch}")
    if (_num(r.get("code_dirty")) or 0) > 0:
        say("WARN", f"{THOR_SRC}: {r['code_dirty']} local edits to tracked files (robot-only changes? commit them back)")
    # -- numba
    if r.get("numba"):
        say("PASS", f"numba {r['numba']} in {DATA}/venv (the planner's compiled ball flight)")
    else:
        say("FAIL", f"no numba in {DATA}/venv: shadow / returns / rally refuse to start; "
                    f"{DATA}/venv/bin/pip install numba (planning ~3x slower without)")
    # -- console
    up = bool(r.get("console_pid")) and r.get("console_http") == "200"
    if not up:
        say("FAIL", f"console not answering on :{CONSOLE_PORT} (pid '{r.get('console_pid', '')}', http "
                    f"{r.get('console_http', '?')}): scripts/console.sh up")
    unit_en, unit_act = r.get("console_unit_enabled", ""), r.get("console_unit_active", "")
    if unit_en != "enabled":
        say("WARN", "console boot service not installed (after a reboot nobody starts the console): "
                    f"ssh {thor} 'bash {THOR_SRC}/roplay/runtime/g2/console/console.sh install'")
    elif up and unit_act == "active" and r.get("console_unit_pid") == r.get("console_pid"):
        say("PASS", f"console up on :{CONSOLE_PORT}, under its boot service (pid {r['console_pid']})")
    elif up:
        say("WARN", f"console up but started by hand, not by the boot service (unit {unit_act or '?'}): "
                    "scripts/console.sh up restarts it under the service")
    elif unit_en == "enabled":
        say("INFO", f"console boot service enabled, {unit_act or '?'}: systemctl --user status roplay-console")
    if r.get("linger") not in ("yes", None, ""):
        say("WARN", f"loginctl linger is '{r.get('linger')}': the user services (console, Edge-LLM) don't start at "
                    "boot (sudo loginctl enable-linger agi)")
    # -- Edge-LLM
    pp_on = r.get("pingpong_mode") == "on"
    llm_up = r.get("edgellm_active") == "active" and (_num(r.get("edgellm_http")) or 0) > 0
    if pp_on and r.get("pingpong_stale"):
        say("WARN", "ping pong mode's state file is from before the last boot: what it stopped came back at boot. "
                    f"bash {THOR_SRC}/roplay/runtime/g2/pingpong_mode.sh off, then on")
    if pp_on:
        say("PASS" if not llm_up else "INFO",
            f"ping pong mode on (stopped: {r.get('pingpong_stopped') or 'nothing'}); Edge-LLM "
            + ("off, as it should be" if not llm_up else "still up (--keep-llm): it shares cores 11-13"))
    elif llm_up:
        say("PASS", "Edge-LLM up and answering on :18090")
    elif r.get("edgellm_active") == "active":
        say("WARN", "Edge-LLM service active but not answering yet (loading: ~10 min after boot; "
                    f"tail {DATA}/edgellm/serve.log)")
    else:
        say("FAIL", f"Edge-LLM {r.get('edgellm_active') or 'not running'}, and ping pong mode is off: "
                    "systemctl --user start roplay-edgellm (or ping pong mode on, if this is a ping pong session)")
    if pingpong and "pingpong_script" in r and not r.get("pingpong_script"):
        say("FAIL", f"{THOR_SRC}/roplay/runtime/g2/pingpong_mode.sh missing: the Thor's code predates pp6-compute "
                    "(deploy first)")
    elif pingpong and not pp_on:
        say("WARN", "ping pong mode off: voice + Edge-LLM share cores 11-13 with the tracker and the watch: "
                    f"bash {THOR_SRC}/roplay/runtime/g2/pingpong_mode.sh on")
    # -- gate, start pose
    g = r.get("gate", "")
    if g.startswith(("START", "STOP", "PAUSE")):
        say("PASS", f"motion gate closed: {g}")
    elif g.startswith("OPEN"):
        say("FAIL", f"motion gate OPEN ({g}): after a reboot with no console the gate file is gone = OPEN; "
                    "the console brings it up in START")
    else:
        say("WARN", f"motion gate unreadable: {g or '?'}")
    sp, poses = r.get("start_pose") or "default", (r.get("poses") or "").split()
    if sp in poses:
        say("PASS", f"start pose '{sp}' saved")
    else:
        say("FAIL", f"start pose '{sp}' not in {DATA}/poses.json ({' '.join(poses) or 'none'}): START stays locked; "
                    "save it from the console (Robot -> poses)")
    # -- disk
    for m, key in (("/", "disk_root_gb"), ("/data", "disk_data_gb")):
        gb = _num(r.get(key))
        if gb is None:
            say("WARN", f"disk {m}: no reading")
        else:
            say("PASS" if gb >= DISK_MIN_GB[m] else "FAIL", f"disk {m}: {gb:.0f} GB free"
                + ("" if gb >= DISK_MIN_GB[m] else f" (< {DISK_MIN_GB[m]} GB)"))
    # -- cores
    busy = [b for b in (_num(r.get(f"busy_{c}")) for c in (11, 12, 13)) if b is not None]
    say("INFO", f"our cores (user.slice EffectiveCPUs): {r.get('effective') or '?'} (AllowedCPUs "
                f"{r.get('allowed') or '?'})")
    if busy:
        mean = sum(busy) / len(busy)
        each = " / ".join(f"{b:.0f}" for b in busy)
        if mean <= CORES_BUSY_WARN_PCT:
            say("PASS", f"cores 11-13 {each} % busy (idle vendor load ~30 %)")
        else:
            say("WARN", f"cores 11-13 {each} % busy (> {CORES_BUSY_WARN_PCT} % mean; idle vendor load ~30 %): "
                        "something of ours is running (scripts/robot_day_preflight.sh lists strays; "
                        "python -m roplay.rally.cpu_budget --secs 10 --cores 11-13 names them)")
    say("INFO", f"tailscale: {r.get('tailscale') or 'not on the Thor (optional)'}")
    # -- ping pong pieces
    if r.get("stereo_calib"):
        say("PASS", f"stereo calibration {r['stereo_calib'].split('/ping_pong/')[-1]} ({r.get('stereo_calib_age_h')} h old)")
    else:
        say("FAIL", "no stereo calibration (ping_pong/*_check/stereo_calib.json): play_rally_robot.py check")
    age = _num(r.get("setup_session_age_h"))
    if not r.get("setup_session"):
        say("WARN", "no setup session yet (ping_pong/*_setup/session_cal.json): play_rally_robot.py setup")
    elif age is not None and age > SETUP_MAX_AGE_H:
        say("WARN", f"latest setup session is {age:.0f} h old ({r['setup_session'].split('/ping_pong/')[-1]}): setup "
                    "is per placement; run setup again if the robot or the table moved")
    else:
        say("PASS", f"setup session {r['setup_session'].split('/ping_pong/')[-1]} ({age:.0f} h old)")
    # -- GDK
    if gdk is not None:
        L.extend(evaluate_gdk(gdk))
    return L


def evaluate_gdk(g: Dict[str, str]) -> List[Line]:
    L: List[Line] = []
    if g.get("health"):
        L.append(("FAIL", f"robot health: {g['health']}"))
    elif "health" in g:
        L.append(("PASS", "robot health OK (no arm / end / joint errors, no arm e-stops)"))
    soc = _num(g.get("battery"))
    if soc is None:
        L.append(("WARN", "battery: no reading"))
    else:
        L.append(("PASS" if soc >= BATTERY_WARN_PCT else "WARN", f"battery {soc:.0f} %"
                  + ("" if soc >= BATTERY_WARN_PCT else " (charge before a long session)")))
    plug = g.get("plug")
    if plug == "1":
        L.append(("WARN", "charger plugged in: keep its cable out of the person watch's view (12-15: a still clump "
                          "0.65 m up, 13 cm right of the base, maybe the cable); unplug before driving"))
    elif plug == "0":
        L.append(("PASS", "charger out"))
    for side in ("right", "left"):
        err, pos, eff = g.get(f"{side}_err"), _num(g.get(f"{side}_pos")), _num(g.get(f"{side}_effort"))
        if err not in (None, "0"):
            L.append(("FAIL" if pos is not None else "WARN", f"{side} gripper: error {err}"))
            continue
        if pos is None:
            continue
        if pos <= GRIP_CLOSED_POS:
            L.append(("INFO" if side == "left" else "WARN",
                      f"{side} gripper open (pos {pos:+.3f}): no paddle in the hand" + (" (step 0 grips it)" if side == "right" else "")))
        elif side == "left":
            L.append(("INFO", f"left gripper closed (pos {pos:+.3f}, effort {eff})"))
        elif eff is not None and abs(eff) >= GRIP_SQUEEZE_EFFORT:
            L.append(("PASS", f"right gripper holding: pos {pos:+.3f}, effort {eff:.1f} (full effort ~22)"))
        else:
            L.append(("WARN", f"right gripper closed but not squeezing: pos {pos:+.3f}, effort {eff} (< "
                              f"{GRIP_SQUEEZE_EFFORT:.0f}: the paddle wiggles; gripper.py right close-log --to -0.07)"))
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pingpong", action="store_true", help="a ping pong session: expect ping pong mode on")
    ap.add_argument("--no-gdk", action="store_true", help="skip the GDK read")
    ap.add_argument("--branch", default=os.environ.get("ROPLAY_BRANCH", "g2-runtime"))
    ap.add_argument("--thor", default=os.environ.get("ROPLAY_THOR"))
    a = ap.parse_args(argv)
    ov = tvc.load_overrides()
    host = a.thor or ov["thor"]
    thor = tvc.Thor(host)
    lines: List[Line] = []
    mac = subprocess.run(["git", "-C", str(ROOT), "rev-parse", f"refs/heads/{a.branch}"], capture_output=True, text=True)
    mac_head = mac.stdout.strip()
    if not mac_head:
        lines.append(("FAIL", f"no branch {a.branch} in the Mac repo {ROOT}"))
    try:
        ok = thor.run("true", timeout=15).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        lines.append(("FAIL", f"ssh to {host} failed (cable / the Mac's static IP 10.42.1.x / key {tvc.KEY})"))
        return report(lines)
    lines.append(("PASS", f"ssh to {host}"))
    args = " ".join(shlex.quote(x) for x in (THOR_SRC, a.branch, DATA, str(CONSOLE_PORT)))
    rr = thor.run(f"bash -s {args}", stdin=REMOTE_SH, timeout=120)
    gdk = None
    if not a.no_gdk:
        gr = thor.run(f"bash -s {shlex.quote(THOR_SRC)}", stdin=GDK_SH, timeout=60)
        gdk = parse_kv(gr.stdout)
        if gr.returncode != 0 or not gdk:
            lines.append(("FAIL", f"GDK read failed, rc {gr.returncode} (gdk_service up? another GDK client stuck?): "
                                  f"{(gr.stderr or gr.stdout).strip()[-200:]}"))
            gdk = None
    lines += evaluate(parse_kv(rr.stdout), mac_head, a.branch, host, a.pingpong, gdk)
    try:  # the vendor overrides vs the tracked file
        live = tvc.read_live(thor, ov)
        for n, o in ov["overrides"].items():
            s, t = tvc.verdict(tvc.judge(n, o, live))
            lines.append((s, "vendor override " + t))
    except Exception as e:  # noqa: BLE001 -- a read failure is a line on the page, not a crash
        lines.append(("FAIL", f"vendor overrides unreadable: {e}"[:300]))
    return report(lines)


def report(lines: List[Line]) -> int:
    for s, t in lines:
        print(f"{s:<4}  {t}")
    f = sum(s == "FAIL" for s, _ in lines)
    w = sum(s == "WARN" for s, _ in lines)
    print(f"== {f} FAIL, {w} WARN")
    return 0 if f == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
