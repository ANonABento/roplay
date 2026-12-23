"""Robot data feed for the operator console (run ON the Thor, by the console; system python + GDK).

    source ~/app/env.sh ~/app && python3 feed.py          # what the console runs
    python3 feed.py --fake [--snap DIR]                   # no GDK (the Mac): moving joints + snapshot JPEGs
    python3 feed.py --fake --fake-fault "estop:left_arm@2+6,mc=0x0103040000000002@2"   # + injected robot faults

The console starts it while a page is open and stops it after. It only hands over what the GDK
already holds: joint angles as numbers, camera frames as the GDK's own JPEG bytes, depth as raw
Z16 (halved by a strided copy). No decoding, no maths, no drawing here; the laptop does that.
It never touches the motion gate. GDK objects are opened only while wanted (each one costs CPU
while it exists: Robot ~7 % of a core, TF ~6 %, Camera ~2 %; the calls themselves are ~0.02 ms).

stdin  (console -> feed), one JSON line per change:
    {"hz": 2, "cams": {"head": 15, "left": 5, "right": 5}, "depth": 0, "odom": false, "lidar": {"hz": 5, "stride": 2}}
stdout (feed -> console), messages: <u32 length><u8 kind><payload>
    kind 1  state JSON  {"t":"q","ts":robot s,"q":[joint angles in `names` order]}      (forwarded as is)
    kind 2  other JSON  names / health / power / odom / status                          (read by the console)
                        health: {"faults": [{id, kind, code, text}], "errors": [...], "estop": {...}} (vendor_faults)
    kind 3  frame       <u8 cam><u64 camera stamp ns><u64 read ns><u16 w><u16 h><u8 enc> + bytes
                        cam 0 head, 1 left wrist, 2 right wrist, 3 head depth, 4/5 head stereo left/right,
                        6/7 front/back LiDAR; enc 0 JPEG, 1 Z16 LE, 2 LiDAR xyz f32 LE in its own frame
                        (w = points, h = stride: every stride-th point of the sweep, a strided copy)
Exits when stdin closes (the console went away).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import struct
import sys
import time

CAMS = ("head", "left", "right", "depth", "stereo_l", "stereo_r", "lidar_f", "lidar_b")
COLOR = ("head", "left", "right", "stereo_l", "stereo_r")
LIDAR_STEP = 22  # bytes per point as the GDK holds it: x y z f32, reflectivity u8, tag u8, timestamp u64
# Camera objects, opened per group so the 1920x1536 stereo pair is only subscribed while it is shown
# (+0.7 % of a core). The fisheyes and wrist depth exist in the GDK but publish nothing on this robot.
GROUPS = {"main": ("head", "left", "right", "depth"), "stereo": ("stereo_l", "stereo_r"), "lidar": ("lidar_f", "lidar_b")}
FRAME_HDR = struct.Struct("<BQQHHB")
MSG_HDR = struct.Struct("<IB")
HEALTH_EVERY, POWER_EVERY, ODOM_HZ = 0.5, 2.0, 10.0
CONTACT_EVERY = 10.0  # s between reads of the vendor's contact detection config (a ~0.3 ms service call; it changes
# only when someone runs vendor_safety on/off): rides the power message as "contact" (Robot -> Settings read-back)
CAM_IDLE_S = float(os.environ.get("ROPLAY_FEED_IDLE_S", "10"))  # Camera dropped / TF shed after this long unwanted
OUT = 1


def write(kind: int, *parts) -> None:
    """One message, one writev (no copy of the frame bytes; they go straight from the GDK's array)."""
    n = sum(len(memoryview(p).cast("B")) for p in parts)
    bufs = [MSG_HDR.pack(n + 1, kind), *parts]
    total, done = n + MSG_HDR.size, 0
    while done < total:  # a blocking pipe write is whole unless a signal cuts it; finish it if so
        k = os.writev(OUT, bufs)
        done += k
        if done < total:
            flat = b"".join(bytes(memoryview(b).cast("B")) for b in bufs)[k:]
            bufs = [flat]


def jmsg(kind: int, obj) -> None:
    write(kind, json.dumps(obj, separators=(",", ":")).encode())


class Wants:
    def __init__(self):
        self.hz, self.cams, self.depth, self.odom = 0.0, {}, 0.0, False
        self.lidar, self.stride = 0.0, 2

    def update(self, m: dict) -> None:
        self.hz = min(max(float(m.get("hz") or 0), 0.0), 50.0)
        self.cams = {k: min(max(float(v or 0), 0.0), 30.0) for k, v in (m.get("cams") or {}).items() if k in COLOR}
        self.depth = min(max(float(m.get("depth") or 0), 0.0), 15.0)
        self.odom = bool(m.get("odom"))
        li = m.get("lidar") if isinstance(m.get("lidar"), dict) else {}
        self.lidar = min(max(float(li.get("hz") or 0), 0.0), 10.0)
        self.stride = int(min(max(int(li.get("stride") or 2), 1), 16))

    def cam_rates(self) -> dict:
        r = {k: v for k, v in self.cams.items() if v > 0}
        if self.depth > 0:
            r["depth"] = self.depth
        if self.lidar > 0:
            r["lidar_f"] = r["lidar_b"] = self.lidar
        return r


def lidar_frame(ts: int, data, stride: int):
    """Every stride-th point's x y z (12 of its 22 bytes): a strided copy, no maths."""
    import numpy as np

    a = np.asarray(data, dtype=np.uint8)
    n = len(a) // LIDAR_STEP
    xyz = np.ascontiguousarray(a[:n * LIDAR_STEP].reshape(n, LIDAR_STEP)[::stride, :12])
    return ts, len(xyz), stride, 2, xyz


def _g2base():
    """runtime/g2/g2base.py, next to this folder (standalone: stdlib only, no GDK import)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)
    import g2base

    return g2base


def _rails():
    return tuple(_g2base().RAILS.values())


def _vf():
    """runtime/g2/vendor_faults.py (stdlib only), next to g2base."""
    _g2base()
    import vendor_faults

    return vendor_faults


def health_msg(faults: list) -> dict:
    """The health message: the structured faults (the console's FaultWatch) and the old errors / estop fields."""
    vf = _vf()
    return {"t": "health", "faults": faults, "errors": vf.errors_of(faults), "estop": vf.estops_of(faults)}


def base_readiness(task_state, whole_body, power, errors=None) -> dict:
    """The base row's data: {ready, why, task, chassis_error, rails, plug, pedal_fault (info only)}."""
    return _g2base().readiness(task_state, whole_body, power, errors)


# ---------------------------------------------------------------- sources
class GdkSource:
    def __init__(self):
        import agibot_gdk as g

        self.g = g
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("gdk_init failed")
        time.sleep(1.5)  # DDS discovery
        self.robot = g.Robot()
        self.cams, self.tf = {}, None
        self.types = {"head": g.CameraType.kHeadColor, "left": g.CameraType.kHandLeftColor,
                      "right": g.CameraType.kHandRightColor, "depth": g.CameraType.kHeadDepth,
                      "stereo_l": g.CameraType.kHeadStereoLeft, "stereo_r": g.CameraType.kHeadStereoRight,
                      "lidar_f": g.LidarType.kLidarFront, "lidar_b": g.LidarType.kLidarBack}
        self.stride = 2
        self.ends = ("left_end_state", "right_end_state")
        self.names = None

    def state(self):
        js = self.robot.get_joint_states()
        rows = js["states"]
        es = self.robot.get_end_state()
        names = [r["name"] for r in rows] + [n for e in self.ends for n in es[e]["names"]]
        q = [r["position"] for r in rows] + [s["position"] for e in self.ends for s in es[e]["end_states"]]
        self._rows, self._es = rows, es
        return names, q

    def health(self) -> dict:
        """The robot's own faults (vendor_faults.read: one structured list; `errors` / `estop` as before for the
        status rows). Cached topics: ~0.02 ms a call."""
        r = self.robot
        w = r.get_whole_body_status()
        faults = _vf().read(r.get_motion_control_status(), w, getattr(self, "_rows", ()), getattr(self, "_es", {}) or {})
        return health_msg(faults)

    def power(self) -> dict:
        p = self.robot.get_chassis_power_state()
        bats = [b for b in getattr(p, "battery_states", ()) if hasattr(b, "battery_soc")]  # a GDK vector, one per pack
        out = {"t": "power", "plug": int(getattr(p, "charge_plug_insert_state", -1)),
               "pedal": int(getattr(p, "emergency_stop_pedal_state", -1)),
               "pedal_fault": int(getattr(p, "emergency_stop_pedal_fault_state", -1)),
               "board_c": getattr(p, "chassis_power_board_temperature", None)}
        if bats:
            out.update(soc=round(sum(b.battery_soc for b in bats) / len(bats), 1),
                       v=round(sum(b.battery_output_voltage for b in bats) / len(bats), 1),
                       a=round(sum(b.battery_output_current for b in bats), 1),
                       charging=any(b.battery_charging_status for b in bats),
                       bat_c=max(b.battery_temperature for b in bats),
                       faults=[f"battery {i}: {k}" for i, b in enumerate(bats) for k in dir(b)
                               if k.endswith("fault_state") and getattr(b, k)])
        try:
            out["base"] = self.base(p)
        except Exception as e:  # noqa: BLE001  (the battery row must not go with it)
            out["base"] = {"ready": False, "why": [f"readiness check failed: {e!r}"[:200]]}
        out["contact"] = self.contact()
        return out

    def contact(self) -> dict:
        """The vendor's contact detection as it reads back (vendor_safety.read_contact's fields), at most every
        CONTACT_EVERY s; {"err": ...} when the getter fails. Read-only."""
        now = time.time()
        if now - getattr(self, "_contact_at", 0.0) >= CONTACT_EVERY:
            self._contact_at = now
            try:
                c = self.robot.get_collision_detection_config()
                self._contact = {"enabled": bool(getattr(c, "is_enabled", False)),
                                 "sensitivity": int(getattr(c, "sensitivity", 0) or 0),
                                 "checkout_timeout_ms": int(getattr(c, "checkout_timeout_ms", 0) or 0), "at": round(now, 1)}
            except Exception as e:  # noqa: BLE001
                self._contact = {"err": repr(e)[:200], "at": round(now, 1)}
        return self._contact

    def base(self, p) -> dict:
        """Could the base take a move now (g2base.readiness, the same check every drive runs)? Read-only:
        Pnc.get_task_state(), get_whole_body_status()['chassis_error'], the chassis power rails / plug."""
        got, errs = {"power": p}, {}
        for k, f in (("task", lambda: self._pnc().get_task_state()),
                     ("whole_body", lambda: self.robot.get_whole_body_status())):
            try:
                got[k] = f()
            except Exception as e:  # noqa: BLE001
                got[k], errs[k] = None, repr(e)[:120]
        return base_readiness(got["task"], got["whole_body"], got["power"], errs)

    def _pnc(self):
        if getattr(self, "pnc", None) is None:  # only getters are called on it; it never sends a task
            self.pnc = self.g.Pnc()
        return self.pnc

    def open_cams(self, group: str, on: bool) -> None:
        if on and group not in self.cams:  # Lidar(): ~1 % of a core while it exists
            self.cams[group] = self.g.Lidar() if group == "lidar" else self.g.Camera([self.types[k] for k in GROUPS[group]])
        elif not on and group in self.cams:
            del self.cams[group]  # dropped, never close_camera(): that could stop it for every process

    def frame(self, k: str):
        cam = self.cams.get(next(g for g, ks in GROUPS.items() if k in ks))
        if cam is None:
            return None
        if k.startswith("lidar"):
            try:
                pc = cam.get_latest_pointcloud(self.types[k], 0.0)
            except RuntimeError:
                return None
            if pc is None or pc.point_step != LIDAR_STEP:
                return None
            return lidar_frame(pc.timestamp_ns, pc.data, self.stride)
        try:
            im = cam.get_latest_image(self.types[k], 0.0)
        except RuntimeError:  # "Failed to get latest image": nothing received yet
            return None
        if im is None:
            return None
        d = im.data
        if k == "depth":  # 640x400 Z16 -> 320x200: a strided copy of every other pixel, no maths
            import numpy as np

            d = np.ascontiguousarray(d.view("<u2").reshape(im.height, im.width)[::2, ::2])
            return im.timestamp_ns, d.shape[1], d.shape[0], 1, d
        return im.timestamp_ns, im.width, im.height, 0, d

    def open_odom(self, on: bool) -> None:
        """TF can't be closed: dropping it leaves its ~4 % running (measured), so the loop restarts the
        whole feed once odometry has been unwanted for a while."""
        if on and self.tf is None:
            self.tf = self.g.TF()

    def odom(self):
        """odom's pose in base_link as the TF tree gives it (the laptop inverts it)."""
        for x in self.tf.get_all_tf_from_base_link():
            if x.child_frame_id == "odom":
                t = x.transform
                return [t.translation.x, t.translation.y, t.translation.z], \
                       [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]
        return None


class FakeSource:
    """For the Mac: the snapshot pose with the right arm waving, snapshot JPEGs as camera frames."""

    def __init__(self, snap: str, fault_schedule: str = ""):
        self.snap, self.t0 = snap, time.time()
        vf = _vf()
        self.vendor = vf.FakeVendor()
        if self.vendor.load().get("spec") != fault_schedule:  # (a feed restart, to shed odometry, keeps the faults)
            self.vendor.save({"spec": fault_schedule, "faults": vf.parse_schedule(fault_schedule, self.t0)})
        pose = os.path.join(snap, "..", "pose_tf.json") if not os.path.exists(os.path.join(snap, "pose_tf.json")) \
            else os.path.join(snap, "pose_tf.json")
        try:
            self.q0 = dict(json.load(open(pose))["joints"])
        except (OSError, ValueError, KeyError):
            self.q0 = {}
        for n in ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"):
            self.q0.setdefault(n, 0.0)
        self.jpeg = {}
        # (a saved eyes look works as a snapshot too: <stamp>_look/ holds the head frames, ../raw the wrists)
        for k, names in (("head", ("head_color.jpg",)), ("left", ("left_wrist_color.jpg", "../raw/look_left_wrist_color.jpg")),
                         ("right", ("right_wrist_color.jpg", "../raw/look_right_wrist_color.jpg"))):
            for f in names:
                try:
                    self.jpeg[k] = open(os.path.join(snap, f), "rb").read()
                    break
                except OSError:
                    pass
        self.depth = None  # the snapshot's own head depth (640x400 Z16), halved as the GDK source halves it
        try:
            import numpy as np

            d = np.load(os.path.join(snap, "head_depth.npy"))
            if d.ndim == 2 and d.shape[0] >= 2 and d.shape[1] >= 2:
                self.depth = np.ascontiguousarray(d[::2, ::2]).astype("<u2")
        except (OSError, ValueError, ImportError):
            pass
        self.cams, self.tf = {}, None
        self.x = 0.0
        self.stride = 2
        self.sweeps = {}
        try:
            import numpy as np

            lz = os.path.join(snap, "lidar_static.npz")
            if not os.path.isfile(lz):  # (a saved look has no sweeps: the default snapshot's)
                lz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "data", "robot", "g2_2026-11-28", "lidar_static.npz")
            z = np.load(lz)
            for k, n in (("lidar_f", "front"), ("lidar_b", "back")):
                self.sweeps[k] = [z[f] for f in z.files if f.startswith(n + "_") and not f.endswith("_ts")]
        except (OSError, ValueError, KeyError):
            pass

    def state(self):
        t = time.time() - self.t0
        q = dict(self.q0)
        tr = self._traj()
        if tr is not None:  # $ROPLAY_FAKE_TRAJ: a saved run's arm, looped (the measured joints when it has them)
            ts, names = tr["t"], tr["names"]
            tt = ts[0] + (t % max(1e-3, ts[-1] - ts[0]))
            i = max(0, min(len(ts) - 2, next((k for k in range(len(ts) - 1) if ts[k + 1] > tt), len(ts) - 2)))
            a = (tt - ts[i]) / max(1e-6, ts[i + 1] - ts[i])
            for k, n in enumerate(names):
                x, y = tr["q"][i][k], tr["q"][i + 1][k]
                if x is not None and y is not None:
                    q[n] = x + a * (y - x)
            return list(q), list(q.values())
        for n, a, w in (("idx61_arm_r_joint1", 0.3, 0.5), ("idx64_arm_r_joint4", 0.25, 0.7), ("idx11_head_joint1", 0.3, 0.2)):
            if n in q:
                q[n] += a * math.sin(w * t)
        q["idx71_gripper_r_inner_joint1"] = -0.39 + 0.39 * math.sin(0.9 * t)
        return list(q), list(q.values())

    _tr = False
    vendor = None  # vendor_faults.FakeVendor (set in __init__)

    def _traj(self):
        if self._tr is False:
            self._tr = None
            p = os.environ.get("ROPLAY_FAKE_TRAJ")
            if p:
                try:
                    x = json.load(open(p))
                    self._tr = x.get("real") or x.get("rehearsal")
                except (OSError, ValueError):
                    pass
        return self._tr

    def health(self):
        """Faults injected by schedule (--fake-fault / $ROPLAY_FAKE_FAULT, vendor_faults.FakeVendor): a file both
        this feed and fault_clear.py --fake read, so the fake console's guided clear clears them."""
        return health_msg(self.vendor.active() if self.vendor else [])

    def power(self):
        # ROPLAY_FAKE_PEDAL / ROPLAY_FAKE_PEDAL_FAULT: a pressed / faulted e-stop pedal on the Mac (the status list's view)
        # ROPLAY_FAKE_BASE_TASK / ROPLAY_FAKE_CHASSIS_ERROR: a stuck nav task (6) / a chassis error (the base row)
        import types

        pf = int(os.environ.get("ROPLAY_FAKE_PEDAL_FAULT", "0"))
        cp = types.SimpleNamespace(charge_plug_insert_state=0, emergency_stop_pedal_fault_state=pf,
                                   **{f: 1 for f in _rails()})
        st = int(os.environ.get("ROPLAY_FAKE_BASE_TASK", "0"))
        task = types.SimpleNamespace(id=3 if st else 0, state=st, type=4 if st else 0, message="")
        # ROPLAY_FAKE_CONTACT: "off" (the robot after a boot, read 12-12: off, sensitivity 3, checkout 5) or
        # "on:<sensitivity>:<checkout ms>" (what vendor_safety on sets: on:2:10)
        cf = os.environ.get("ROPLAY_FAKE_CONTACT", "off").split(":")
        contact = (self.vendor.contact() if self.vendor else None) or {"enabled": cf[0] == "on", "sensitivity": int(cf[1]) if len(cf) > 1 else 3,
                                            "checkout_timeout_ms": int(cf[2]) if len(cf) > 2 else 5}
        contact["at"] = round(time.time(), 1)  # (contact on / off on the fake console: fault_clear --fake --contact)
        return {"t": "power", "soc": 87.5, "v": 48.6, "a": 3.7, "charging": False, "plug": 0, "contact": contact,
                "pedal": int(os.environ.get("ROPLAY_FAKE_PEDAL", "0")),
                "pedal_fault": pf, "bat_c": 31, "board_c": 50, "faults": [],
                "base": base_readiness(task, {"chassis_error": int(os.environ.get("ROPLAY_FAKE_CHASSIS_ERROR", "0"))}, cp)}

    def open_cams(self, group, on):
        if on:
            self.cams[group] = True
        else:
            self.cams.pop(group, None)

    def frame(self, k):
        ts = time.time_ns()
        if k.startswith("lidar"):
            sw = self.sweeps.get(k)
            if not sw:
                return None
            return lidar_frame(ts, sw[int(time.time() * 5) % len(sw)], self.stride)
        if k == "depth":
            import numpy as np

            if self.depth is not None:  # the snapshot's depth with a sensor's few mm of noise, so it looks live
                n = np.random.default_rng().integers(-2, 3, self.depth.shape, dtype=np.int32)
                d = np.where(self.depth > 0, np.clip(self.depth.astype(np.int32) + n, 1, 65534), 0).astype("<u2")
                return ts, d.shape[1], d.shape[0], 1, d
            y, x = np.mgrid[0:200, 0:320]
            d = (600 + 4 * y + 400 * (1 + np.sin(x / 20 + time.time()))).astype("<u2")
            return ts, 320, 200, 1, d
        b = self.jpeg.get("head" if k.startswith("stereo") else k)
        if b is None:
            return None
        w, h = (640, 400) if k == "head" or k.startswith("stereo") else (1280, 1056)
        return ts, w, h, 0, b

    def open_odom(self, on):
        self.tf = True

    def odom(self):
        self.x = 0.3 * math.sin((time.time() - self.t0) / 6)
        return [-self.x, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]


# ---------------------------------------------------------------- loop
def run(src, wants: Wants) -> None:
    try:  # a bigger pipe: fewer wake-ups for the 400 KB wrist frames (Linux only)
        import fcntl

        fcntl.fcntl(OUT, 1031, 1 << 20)  # F_SETPIPE_SZ
    except Exception:  # noqa: BLE001
        pass
    nxt = {"q": 0.0, "health": 0.0, "power": 0.0, "odom": 0.0}
    last_ts, cam_used, odom_used = {}, {g: 0.0 for g in GROUPS}, 0.0
    names_sent = None
    buf = b""
    stdin = sys.stdin.fileno()
    os.set_blocking(stdin, False)
    jmsg(2, {"t": "status", "msg": "ready", "pid": os.getpid()})
    while True:
        now = time.time()
        rates = wants.cam_rates()
        src.stride = wants.stride
        # GDK objects: open while wanted, dropped after CAM_IDLE_S unwanted
        for g, ks in GROUPS.items():
            if any(k in rates for k in ks):
                cam_used[g] = now
            src.open_cams(g, now - cam_used[g] < CAM_IDLE_S and (g in src.cams or any(k in rates for k in ks)))
        if wants.odom:
            odom_used = now
            src.open_odom(True)
        elif src.tf is not None and now - odom_used > CAM_IDLE_S:
            jmsg(2, {"t": "status", "msg": "restart", "why": "odometry off: a fresh process sheds TF"})
            return

        hz = max(wants.hz, 0.5)
        if now >= nxt["q"]:
            nxt["q"] = max(nxt["q"] + 1 / hz, now)
            names, q = src.state()
            if names != names_sent:
                jmsg(2, {"t": "names", "joints": names})
                names_sent = names
            jmsg(1, {"t": "q", "ts": round(now, 3), "q": [round(x, 4) for x in q]})
        if now >= nxt["health"]:
            nxt["health"] = now + HEALTH_EVERY
            jmsg(2, src.health())
        if now >= nxt["power"]:
            nxt["power"] = now + POWER_EVERY
            try:
                jmsg(2, src.power())
            except Exception as e:  # noqa: BLE001
                jmsg(2, {"t": "power", "err": repr(e)[:200]})
        if wants.odom and src.tf is not None and now >= nxt["odom"]:
            nxt["odom"] = now + 1 / ODOM_HZ
            o = src.odom()
            if o:
                jmsg(2, {"t": "odom", "ts": round(now, 3), "p": [round(x, 4) for x in o[0]], "q": [round(x, 5) for x in o[1]]})
        if src.cams:
            for k, fps in rates.items():
                due = nxt.get(k, 0.0)
                if now < due:
                    continue
                nxt[k] = max(due + 1 / fps, now)
                f = src.frame(k)
                if f is None or f[0] == last_ts.get(k):
                    continue
                last_ts[k] = f[0]
                ts, w, h, enc, data = f
                write(3, FRAME_HDR.pack(CAMS.index(k), ts, time.time_ns(), w, h, enc), data)

        due = [nxt["q"], nxt["health"], nxt["power"]] + [nxt.get(k, 0.0) for k in rates]
        if wants.odom:
            due.append(nxt["odom"])
        wait = max(0.0, min(due) - time.time())
        r, _, _ = select.select([stdin], [], [], min(wait, 1.0))
        if r:
            try:
                chunk = os.read(stdin, 65536)
            except BlockingIOError:
                chunk = None
            if chunk == b"":
                return  # console gone
            if chunk:
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for ln in lines:
                    try:
                        wants.update(json.loads(ln))
                    except (ValueError, TypeError, AttributeError):
                        continue
                    for k in ("q", "odom", *CAMS):  # a new rate starts now, not on the old schedule
                        nxt[k] = 0.0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fake", action="store_true", help="no GDK: moving joints and snapshot JPEGs")
    ap.add_argument("--fake-fault", default=os.environ.get("ROPLAY_FAKE_FAULT", ""),
                    help="--fake: faults to inject, '<id>[=<code>]@<start s>[+<cause s>]', comma separated "
                         "(vendor_faults.parse_schedule)")
    ap.add_argument("--snap", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "..", "..", "..", "..", "data", "robot", "g2_2026-11-28"))
    a = ap.parse_args(argv)
    global OUT
    # Our messages get a private copy of stdout; fd 1 becomes stderr, so whatever the GDK's C++
    # prints ("Init glog...", DDS) can't land in the binary stream.
    OUT = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        src = FakeSource(a.snap, a.fake_fault) if a.fake else GdkSource()
    except Exception as e:  # noqa: BLE001
        jmsg(2, {"t": "status", "msg": "failed", "err": repr(e)[:300]})
        sys.exit(1)
    try:
        run(src, Wants())
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    os._exit(0)  # skip gdk_release: it sometimes aborts after all work is done (GDK 4.1.5)


if __name__ == "__main__":
    main()
