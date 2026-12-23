"""scripts/thor_vendor_config.py and scripts/preflight.py: the parts that run on the Mac (no robot, no ssh)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import preflight as pf  # noqa: E402
import thor_vendor_config as tvc  # noqa: E402

VENDOR_YAML = """control_frequency_hz: 1000
interface: "can"        #设置canFD通信接口
joints_name: ["idx71_gripper_r_inner_joint1"]
default_force: false
default_force_data: [0.5]   # startup force
default_speed: false
"""


def test_set_yaml_keys_changes_only_those_lines():
    new = tvc.set_yaml_keys(VENDOR_YAML, {"default_force": True, "default_force_data": [0.85]})
    old_l, new_l = VENDOR_YAML.splitlines(), new.splitlines()
    changed = [(a, b) for a, b in zip(old_l, new_l) if a != b]
    assert changed == [("default_force: false", "default_force: true"),
                       ("default_force_data: [0.5]   # startup force", "default_force_data: [0.85]   # startup force")]
    assert tvc.read_yaml_keys(new, ["default_force", "default_force_data"]) == {"default_force": True,
                                                                                "default_force_data": [0.85]}
    # and back: the vendor file again, byte for byte
    assert tvc.set_yaml_keys(new, {"default_force": False, "default_force_data": [0.5]}) == VENDOR_YAML


def test_set_yaml_keys_appends_a_missing_key_and_ignores_prefixes():
    t = "default_force_data: [0.5]\n"
    new = tvc.set_yaml_keys(t, {"default_force": True})
    assert new == "default_force_data: [0.5]\ndefault_force: true\n"
    assert tvc.read_yaml_keys(t, ["default_force"]) == {"default_force": None}


def test_cpu_list():
    assert tvc.cpu_list("7-8,11-13") == [7, 8, 11, 12, 13]
    assert tvc.cpu_list("11 12 13") == [11, 12, 13]
    assert tvc.cpu_list("") == []


def test_tracked_file_loads_and_defaults_are_safe():
    ov = tvc.load_overrides()
    o = ov["overrides"]
    assert o["gripper_force"]["want"] == {"default_force": True, "default_force_data": [0.85]}
    assert o["gripper_force"]["apply"] and o["gripper_force"]["reboot"]
    assert not o["dds_record"]["apply"]  # the user's call, off by default
    # cpus: the user chose 3-7,11-13 on 12-16; applied for this boot only (a reboot brings back the vendor's 11-13)
    assert not o["cpus"]["apply"] or not o["cpus"]["persist"]
    assert not set(tvc.cpu_list(o["cpus"]["want"])) & set(tvc.NEVER_CORES)


def _live(text_by_file, mtime=100, btime=200, eff="11-13", procs=()):
    return {"btime": btime, "items": {
        "gripper_force": {"files": {f: {"path": f.replace("~", "/home/agi"), "text": t, "mtime": mtime,
                                        "writable": True} for f, t in text_by_file.items()}},
        "cpus": {"allowed": eff, "effective": eff, "persist": None, "runtime": None, "self_allowed": eff},
        "dds_record": {"procs": list(procs), "stopped": None}}}


def test_judge_and_verdict():
    ov = tvc.load_overrides()
    files = ov["overrides"]["gripper_force"]["files"]
    want = tvc.set_yaml_keys(VENDOR_YAML, ov["overrides"]["gripper_force"]["want"])
    # all four at 0.85, written before the boot: in force
    live = _live({f: want for f in files})
    js = {n: tvc.judge(n, o, live) for n, o in ov["overrides"].items()}
    assert js["gripper_force"]["state"] == "want" and not js["gripper_force"]["pending_reboot"]
    assert tvc.verdict(js["gripper_force"])[0] == "PASS"
    cpus = ov["overrides"]["cpus"]
    assert tvc.verdict(tvc.judge("cpus", dict(cpus, apply=False), live))[0] == "PASS"  # vendor 11-13, not applied
    if cpus["apply"]:  # applied but a reboot brought back the vendor's 11-13: flagged; in force: passes
        assert tvc.verdict(js["cpus"])[0] == "FAIL"
        assert tvc.verdict(tvc.judge("cpus", cpus, _live({}, eff=cpus["want"])))[0] == "PASS"
    assert js["dds_record"]["state"] == "want"           # not running
    assert tvc.verdict(js["dds_record"])[0] == "WARN"   # ...though not tracked as stopped
    # written after the boot: pending reboot
    live = _live({f: want for f in files}, mtime=300)
    assert tvc.verdict(tvc.judge("gripper_force", ov["overrides"]["gripper_force"], live))[0] == "WARN"
    # one file left at the vendor value: mixed -> FAIL
    t = {f: want for f in files}
    t[files[2]] = VENDOR_YAML
    j = tvc.judge("gripper_force", ov["overrides"]["gripper_force"], _live(t))
    assert j["state"] == "mixed" and tvc.verdict(j)[0] == "FAIL"
    # cores widened while the record says not applied: WARN
    j = tvc.judge("cpus", dict(cpus, apply=False), _live(t, eff=cpus["want"]))
    assert j["state"] == "want" and tvc.verdict(j)[0] == "WARN"


class FakeThor:
    """Records writes; serves `cat` of the file it was told about."""

    def __init__(self, files):
        self.files, self.cmds, self.dry, self.host = dict(files), [], False, "fake"
        self.staged = None

    def write(self, cmd, stdin=None, sudo=False, timeout=60):
        self.cmds.append((cmd, sudo))
        if stdin is not None and cmd.endswith(".new"):
            self.staged = stdin
        if cmd.startswith("cp ") and cmd.split()[1].endswith(".new"):
            self.files[cmd.split()[2].strip("'")] = self.staged
        return True, ""

    def run(self, cmd, stdin=None, timeout=60):
        p = cmd.split(" ", 1)[1].strip("'")
        return subprocess.CompletedProcess(cmd, 0, self.files.get(p, ""), "")


def test_apply_and_undo_yaml_keys_with_backup_and_read_back():
    ov = tvc.load_overrides()
    o = ov["overrides"]["gripper_force"]
    paths = {f: f.replace("~", "/home/agi") for f in o["files"]}
    thor = FakeThor({p: VENDOR_YAML for p in paths.values()})
    live = _live({f: VENDOR_YAML for f in o["files"]})
    for f in o["files"]:
        live["items"]["gripper_force"]["files"][f]["writable"] = f.endswith("left_config.yaml")
    assert tvc.do_yaml_keys(thor, ov, "gripper_force", o, live, "want")
    for p in paths.values():
        assert tvc.read_yaml_keys(thor.files[p], o["want"]) == o["want"]
    # every write is preceded by a backup (cp -p) of the same file; sudo only where the file isn't ours
    backups = [c for c, _ in thor.cmds if " cp --preserve=mode,timestamps " in c]
    assert len(backups) == 4
    sudo_writes = [c for c, s in thor.cmds if s]
    assert len(sudo_writes) == 2 and all("right_config" in c for c in sudo_writes)
    # undo puts the vendor values back
    live2 = _live({f: thor.files[p] for f, p in paths.items()})
    assert tvc.do_yaml_keys(thor, ov, "gripper_force", o, live2, "vendor")
    assert all(thor.files[p] == VENDOR_YAML for p in paths.values())


def test_sudo_never_takes_stdin_and_keeps_the_password_out_of_python():
    t = tvc.Thor("agi@nowhere")
    with pytest.raises(ValueError):
        t.write("cp a b", stdin="x", sudo=True)
    assert tvc.SUDO == 'sudo -k -S -p ""'  # -k: always reads the password, so it can't reach the command's stdin
    assert "security find-generic-password -a agi -s roplay-thor-sudo -w" == tvc.SUDO_KEYCHAIN


def test_slice_cpus_refuses_never_cores():
    ov = tvc.load_overrides()
    o = dict(ov["overrides"]["cpus"], want="0,11-13")
    thor = FakeThor({})
    thor.dry = True
    assert not tvc.do_slice_cpus(thor, ov, "cpus", o, _live({}), "want")


@pytest.mark.skipif(sys.platform != "linux", reason="the Thor-side reader reads /proc")
def test_read_py_runs(tmp_path):
    f = tmp_path / "u.yaml"
    f.write_text(VENDOR_YAML)
    spec = {"g": {"kind": "yaml_keys", "files": [str(f)], "backup_dir": str(tmp_path)}}
    r = subprocess.run([sys.executable, "-", json.dumps(spec)], input=tvc.READ_PY, capture_output=True, text=True)
    assert json.loads(r.stdout)["items"]["g"]["files"][str(f)]["text"] == VENDOR_YAML


# ------------------------------------------------------------------ preflight
REMOTE_OK = {
    "host": "thor", "uptime": "up 2 hours", "code_head": "abc123", "code_branch": "g2-runtime", "code_dirty": "0",
    "bare_head": "abc123", "numba": "0.60.0", "console_pid": "4242", "console_http": "200",
    "console_unit_enabled": "enabled", "console_unit_active": "active", "console_unit_pid": "4242",
    "edgellm_active": "active", "edgellm_http": "1", "pingpong_mode": "off", "gate": "START at start pose 'default'",
    "start_pose": "default", "poses": "default tidy", "disk_root_gb": "40", "disk_data_gb": "500",
    "allowed": "11-13", "effective": "11-13", "busy_11": "30", "busy_12": "25", "busy_13": "35",
    "tailscale": "", "stereo_calib": "/data/roplay/ping_pong/20261215_101010_check/stereo_calib.json",
    "stereo_calib_age_h": "20", "setup_session": "/data/roplay/ping_pong/20261216_080000_setup/session_cal.json",
    "setup_session_age_h": "1", "linger": "yes",
    "pingpong_script": "~/roplay_git/roplay/runtime/g2/pingpong_mode.sh",
}


def _lines(remote, **kw):
    return pf.evaluate(remote, mac_head="abc123", **kw)


def test_preflight_all_pass():
    lines = _lines(REMOTE_OK)
    assert [s for s, _ in lines if s == "FAIL"] == []
    assert any("Thor code = Mac g2-runtime" in t for _, t in lines)


def test_preflight_catches_old_code_with_the_deploy_recipe():
    lines = _lines(dict(REMOTE_OK, code_head="76da613ffff"))
    fails = [t for s, t in lines if s == "FAIL"]
    assert any("76da613" in t and "pull --ff-only" in t for t in fails)


def test_preflight_console_down_and_hand_started():
    fails = [t for s, t in _lines(dict(REMOTE_OK, console_pid="", console_http="000")) if s == "FAIL"]
    assert any("console" in t for t in fails)
    warns = [t for s, t in _lines(dict(REMOTE_OK, console_unit_pid="0", console_unit_active="inactive")) if s == "WARN"]
    assert any("started by hand" in t for t in warns)


def test_preflight_edgellm_off_is_fine_in_ping_pong_mode():
    off = dict(REMOTE_OK, edgellm_active="inactive", edgellm_http="0")
    assert any(s == "FAIL" and "Edge-LLM" in t for s, t in _lines(off))
    assert not any(s == "FAIL" and "Edge-LLM" in t for s, t in _lines(dict(off, pingpong_mode="on", pingpong_stopped="voice edgellm")))
    # a state file from before a reboot: what it stopped is back
    stale = _lines(dict(REMOTE_OK, pingpong_mode="on", pingpong_stopped="edgellm", pingpong_stale="1"))
    assert any(s == "WARN" and "before the last boot" in t for s, t in stale)


def test_preflight_pingpong_needs_pingpong_mode_sh_deployed():
    assert not any(s == "FAIL" for s, _ in _lines(REMOTE_OK, pingpong=True))
    warn = _lines(REMOTE_OK, pingpong=True)
    assert any(s == "WARN" and "pingpong_mode.sh on" in t for s, t in warn)  # deployed, mode off: turn it on
    old = _lines(dict(REMOTE_OK, pingpong_script=""), pingpong=True)
    assert any(s == "FAIL" and "pingpong_mode.sh missing" in t for s, t in old)


def test_preflight_numba_missing_and_busy_cores_and_stale_setup():
    lines = _lines(dict(REMOTE_OK, numba="", busy_11="90", busy_12="80", busy_13="85", setup_session_age_h="30"))
    assert any(s == "FAIL" and "numba" in t for s, t in lines)
    assert any(s == "WARN" and "11-13" in t for s, t in lines)
    assert any(s == "WARN" and "setup" in t for s, t in lines)


def test_preflight_gdk_lines():
    g = {"battery": "55", "plug": "1", "right_pos": "-0.07", "right_effort": "22.4", "right_err": "0", "health": ""}
    lines = _lines(REMOTE_OK, gdk=g)
    assert any(s == "PASS" and "battery 55" in t for s, t in lines)
    assert any(s == "WARN" and "charger" in t for s, t in lines)          # the cable near the watch's view
    assert any(s == "PASS" and "right gripper" in t for s, t in lines)
    loose = _lines(REMOTE_OK, gdk=dict(g, right_effort="7"))
    assert any(s == "WARN" and "right gripper" in t for s, t in loose)
    assert any(s == "FAIL" and "health" in t for s, t in _lines(REMOTE_OK, gdk=dict(g, health="right_arm_estop")))
