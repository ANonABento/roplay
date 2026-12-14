#!/usr/bin/env python3
"""
GDK 版:MotionControlService 末端负载 Get/Set 整合脚本 + 循环压测。

与 force_controller_params_gdk.py 风格一致 —— 三个子命令:get / set / stress。
服务端实现:set_load_impl.cc
  · SetPayload 会在 arm_{l,r}_end_link 下挂一个虚拟 link (arm_{l,r}_payload)
    存放用户额外负载;首次 Set 某侧时 lazy 创建,之后直接 setLinkInertia 覆盖。
  · mass <= 0 → 虚拟 link 的 mass/com/inertia 全写零,等价 "无 payload"。
  · com 表达在 arm_{l,r}_end_link 坐标系下。
  · inertia 未传 → 服务端默认 diag(1,1,1)。
  · GetPayload 读虚拟 link 当前值;从未 Set 过的一侧返回 (mass=0, com=0, I=diag(1,1,1))。
  · 进程重启 → 虚拟 link 消失,需重新 Set。

消息结构:
  SetPayloadRequest  { Header header; InertiaInfo left_arm; InertiaInfo right_arm; string uuid }
  GetPayloadResponse { Header header; int32 result; string reason;
                       InertiaInfo left_arm; InertiaInfo right_arm; string uuid }
  InertiaInfo        { double mass; repeated double center_of_mass[3]; repeated double inertia[9] }

共用开关:
  --timeout         等待响应超时 (秒, default 5)
  --node-name       DDS Node 名
  --processor-name  agibotdds.init(processor_name)
  --compact-json    JSON 单行

----------------------------------------------------------------------------
子命令: get — 查询当前两臂虚拟 payload link
----------------------------------------------------------------------------
  python3 payload_gdk.py get                    # 默认 text
  python3 payload_gdk.py get --format json
  python3 payload_gdk.py get --format both

----------------------------------------------------------------------------
子命令: set — 下发一次 payload
----------------------------------------------------------------------------
  # 设左臂:1.5kg,质心 (0,0,0.08) in arm_l_end_link 系,不传 inertia (服务端默认 diag(1,1,1))
  python3 payload_gdk.py set --target left -m 1.5 -c 0 0 0.08

  # 清除右臂 (mass<=0 → 虚拟 link 写零)
  python3 payload_gdk.py set --target right --clear

  # 双臂同值
  python3 payload_gdk.py set --target both -m 1.0 -c 0 0 0.05

  # 双臂分别不同 + 右臂给惯性矩阵
  python3 payload_gdk.py set --target both \\
      --left-mass  1.0 --left-com  0 0 0.05 \\
      --right-mass 2.0 --right-com 0 0 0.07 \\
      --right-inertia 0.01 0 0  0 0.01 0  0 0 0.005

  # Set 后回读确认
  python3 payload_gdk.py set --target left -m 1.5 -c 0 0 0.08 --verify

  # Preset 预设
  python3 payload_gdk.py set --preset small_tool
  python3 payload_gdk.py set --preset clear_both

----------------------------------------------------------------------------
子命令: stress — 循环压测
----------------------------------------------------------------------------
  # 纯 Get 压测
  python3 payload_gdk.py stress --mode get --iters 1000

  # 纯 Set 压测:在 preset 列表里 round-robin
  python3 payload_gdk.py stress --mode set --iters 500 \\
      --preset small_tool --preset clear_both

  # Set + Get 交替 (验证两个 RPC 不互相干扰)
  python3 payload_gdk.py stress --mode mixed --iters 2000 \\
      --preset small_tool --preset large_tool

  # 限流
  python3 payload_gdk.py stress --mode get --iters 1000 --interval 0.05

压测行为:
  - 每 --report-every 次打印窗口 qps / p50 / p95 / cum_fail,默认 200
  - 结束时打印总统计 (按 kind=set/get 分类)
  - 失败原因走 stderr 即时打印
  - Ctrl-C 中断仍打印已完成的统计
  - --preset 可重复,按顺序 round-robin
  - mixed 模式 --mixed-set-ratio 控制 set 占比 (0.0..1.0, 默认 0.5)

依赖:agibot_gdk(DDS) + genie_msgs_pb + mc_msgs_pb + google.protobuf。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("DYLOG_log_dir", "/tmp/")
os.environ.setdefault("DYLOG_minloglevel", "3")   # dylog: 3=FATAL，屏蔽 INFO/WARN
os.environ.setdefault("DYLOG_logtostderr", "0")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("GLOG_logtostderr", "0")

try:
    from agibot_gdk import dds as agibotdds
except ImportError:
    print("需要 agibot_gdk(DDS)。", file=sys.stderr)
    raise

try:
    from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
    from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse
    from genie_msgs_pb.msg.InertiaInfo_pb2 import InertiaInfo  # noqa: F401  (proto 依赖)
    from mc_msgs_pb.mc_service_pb2 import SetPayloadRequest, GetPayloadResponse
except ImportError as e:
    print(f"缺少 Python protobuf 包(genie_msgs_pb / mc_msgs_pb):{e}", file=sys.stderr)
    raise

try:
    from google.protobuf.json_format import MessageToDict
except ImportError:
    MessageToDict = None  # type: ignore


SET_REQ_TOPIC = "/MotionControlService/SetPayload/request"
SET_RESP_TOPIC = "/MotionControlService/SetPayload/response"
GET_REQ_TOPIC = "/MotionControlService/GetPayload/request"
GET_RESP_TOPIC = "/MotionControlService/GetPayload/response"


# =============================================================================
# Preset 定义
# =============================================================================
# 每个 preset 是一个 "side → (mass, com, inertia)" 映射,None 的字段走服务端默认。
# inertia == None → proto 字段留空 → 服务端用 diag(1,1,1)。
# mass <= 0 → 服务端写零 (clear)。
PresetSide = Dict[str, Any]    # keys: mass: float, com: [3], inertia: [9] or None
Preset = Dict[str, PresetSide]  # keys subset of {"left", "right"}

PRESETS: Dict[str, Preset] = {
    "small_tool": {
        "left":  {"mass": 0.5, "com": [0.0, 0.0, 0.05], "inertia": None},
        "right": {"mass": 0.5, "com": [0.0, 0.0, 0.05], "inertia": None},
    },
    "large_tool": {
        "left":  {"mass": 2.0, "com": [0.0, 0.0, 0.10],
                  "inertia": [0.02, 0, 0,  0, 0.02, 0,  0, 0, 0.01]},
        "right": {"mass": 2.0, "com": [0.0, 0.0, 0.10],
                  "inertia": [0.02, 0, 0,  0, 0.02, 0,  0, 0, 0.01]},
    },
    "clear_both": {
        "left":  {"mass": 0.0, "com": [0.0, 0.0, 0.0], "inertia": None},
        "right": {"mass": 0.0, "com": [0.0, 0.0, 0.0], "inertia": None},
    },
    "asymmetric": {
        "left":  {"mass": 1.0, "com": [0.0, 0.0, 0.05], "inertia": None},
        "right": {"mass": 2.0, "com": [0.0, 0.0, 0.08], "inertia": None},
    },
}


# =============================================================================
# DDS lifecycle + client
# =============================================================================
def _dds_init_if_available(processor_name: str) -> None:
    init_fn = getattr(agibotdds, "init", None)
    if callable(init_fn):
        init_fn(processor_name)


def _dds_shutdown_if_available() -> None:
    shutdown_fn = getattr(agibotdds, "shutdown", None)
    if callable(shutdown_fn):
        shutdown_fn()


class PayloadClient:
    """同一 node 上同时订阅 Get 和 Set 响应,uuid 回调匹配。"""

    def __init__(self, node_name: str = "payload_gdk") -> None:
        self._set_uuid: Optional[str] = None
        self._set_resp: Optional[CommonResponse] = None
        self._set_done = False
        self._get_uuid: Optional[str] = None
        self._get_resp: Optional[GetPayloadResponse] = None
        self._get_done = False

        qos = agibotdds.GDKQoS()
        self._node = agibotdds.Node(node_name)
        self._set_pub = self._node.create_publisher(SET_REQ_TOPIC, SetPayloadRequest, qos)
        self._set_sub = self._node.create_subscriber(
            SET_RESP_TOPIC, CommonResponse, qos, self._on_set_response
        )
        self._get_pub = self._node.create_publisher(GET_REQ_TOPIC, CommonRequest, qos)
        self._get_sub = self._node.create_subscriber(
            GET_RESP_TOPIC, GetPayloadResponse, qos, self._on_get_response
        )
        time.sleep(0.05)

    def _on_set_response(self, data: CommonResponse, _info=None) -> None:
        if not self._set_uuid or data.uuid != self._set_uuid:
            return
        self._set_resp = data
        self._set_done = True

    def _on_get_response(self, data: GetPayloadResponse, _info=None) -> None:
        if not self._get_uuid or data.uuid != self._get_uuid:
            return
        self._get_resp = data
        self._get_done = True

    def get(self, timeout: float = 5.0) -> GetPayloadResponse:
        self._get_done = False
        self._get_resp = None
        req = CommonRequest()
        req.uuid = str(uuid.uuid4())
        self._get_uuid = req.uuid
        self._get_pub.publish(req)
        t0 = time.time()
        while not self._get_done and time.time() - t0 < timeout:
            time.sleep(0.001)
        if not self._get_done or self._get_resp is None:
            raise TimeoutError(f"{timeout}s 内未收到 Get 响应 (uuid={self._get_uuid})")
        return self._get_resp

    def set(self, req: SetPayloadRequest, timeout: float = 5.0) -> CommonResponse:
        self._set_done = False
        self._set_resp = None
        req.uuid = str(uuid.uuid4())
        self._set_uuid = req.uuid
        self._set_pub.publish(req)
        t0 = time.time()
        while not self._set_done and time.time() - t0 < timeout:
            time.sleep(0.001)
        if not self._set_done or self._set_resp is None:
            raise TimeoutError(f"{timeout}s 内未收到 Set 响应 (uuid={self._set_uuid})")
        return self._set_resp


# =============================================================================
# Build + print helpers
# =============================================================================
def fill_inertia_info(msg, mass: float, com: Sequence[float], inertia9: Optional[Sequence[float]]) -> None:
    """按 proto InertiaInfo 填 mass/com[3]/inertia[9];inertia9=None → 字段留空,服务端默认 diag(1,1,1)。
    mass<=0 时服务端视为 clear,inertia 填什么都不影响结果。"""
    msg.mass = float(mass)
    del msg.center_of_mass[:]
    msg.center_of_mass.extend(float(x) for x in com[:3])
    del msg.inertia[:]
    if inertia9 is not None:
        if len(inertia9) < 9:
            raise SystemExit(f"inertia 必须 9 个元素(行优先 3x3),得到 {len(inertia9)}")
        msg.inertia.extend(float(x) for x in inertia9[:9])


def build_set_req_from_spec(
    *,
    left: Optional[Tuple[float, Sequence[float], Optional[Sequence[float]]]] = None,
    right: Optional[Tuple[float, Sequence[float], Optional[Sequence[float]]]] = None,
) -> SetPayloadRequest:
    if left is None and right is None:
        raise SystemExit("SetPayload: 至少要带一侧 (left 或 right)")
    req = SetPayloadRequest()
    if left is not None:
        m, c, i = left
        fill_inertia_info(req.left_arm, m, c, i)
    if right is not None:
        m, c, i = right
        fill_inertia_info(req.right_arm, m, c, i)
    return req


def build_set_req_from_preset(preset_name: str) -> SetPayloadRequest:
    p = PRESETS[preset_name]
    req = SetPayloadRequest()
    if "left" in p:
        s = p["left"]
        fill_inertia_info(req.left_arm, s["mass"], s["com"], s.get("inertia"))
    if "right" in p:
        s = p["right"]
        fill_inertia_info(req.right_arm, s["mass"], s["com"], s.get("inertia"))
    return req


def _fmt_vec(v) -> str:
    lst = list(v)
    if not lst:
        return "[]"
    return "[" + ", ".join(f"{x:.6g}" for x in lst) + "]"


def _print_inertia_side(label: str, info) -> None:
    print(f"[{label}]")
    print(f"  mass           = {info.mass:.6g}")
    print(f"  center_of_mass = {_fmt_vec(info.center_of_mass)}")
    I = list(info.inertia)
    if len(I) == 9:
        print(f"  inertia (行优先)")
        print(f"    [{I[0]:.6g}, {I[1]:.6g}, {I[2]:.6g}]")
        print(f"    [{I[3]:.6g}, {I[4]:.6g}, {I[5]:.6g}]")
        print(f"    [{I[6]:.6g}, {I[7]:.6g}, {I[8]:.6g}]")
    else:
        print(f"  inertia        = {_fmt_vec(I)}")


def print_get_response_text(resp: GetPayloadResponse) -> None:
    print(f"← result={resp.result} reason={resp.reason!r} uuid={resp.uuid!r}")
    if resp.HasField("left_arm"):
        _print_inertia_side("left_arm (arm_l_payload 当前值)", resp.left_arm)
    else:
        print("[left_arm] (未返回)")
    if resp.HasField("right_arm"):
        _print_inertia_side("right_arm (arm_r_payload 当前值)", resp.right_arm)
    else:
        print("[right_arm] (未返回)")


def response_to_dict(resp) -> Dict[str, Any]:
    if MessageToDict is None:
        raise RuntimeError("需要 google.protobuf.json_format.MessageToDict")
    return MessageToDict(resp, preserving_proto_field_name=True)


# =============================================================================
# subcommand: get
# =============================================================================
def cmd_get(client: PayloadClient, args: argparse.Namespace) -> int:
    resp = client.get(timeout=args.timeout)
    if args.format in ("text", "both"):
        print_get_response_text(resp)
    if args.format in ("json", "both"):
        d = response_to_dict(resp)
        sep = "" if args.compact_json else "\n"
        indent = None if args.compact_json else 2
        print(json.dumps(d, indent=indent, ensure_ascii=False), end=sep)
        if args.format == "both":
            print()
    return 0 if resp.result == 0 else 1


# =============================================================================
# subcommand: set
# =============================================================================
def _resolve_side_args(args: argparse.Namespace, side: str):
    """CLI 参数解析某一侧 (mass, com, inertia) —— 优先 --{side}-*,其次公共 -m/-c/-i。
    返回 (mass, com_tuple, inertia_tuple_or_None)。未指定 mass → (None, None, None)。
    --clear → (0.0, (0,0,0), None)。"""
    per_mass = getattr(args, f"{side}_mass")
    per_com = getattr(args, f"{side}_com")
    per_in = getattr(args, f"{side}_inertia")

    if args.clear:
        return 0.0, (0.0, 0.0, 0.0), None

    mass = per_mass if per_mass is not None else args.mass
    if mass is None:
        return None, None, None
    com = tuple(per_com) if per_com is not None else (tuple(args.com) if args.com is not None else (0.0, 0.0, 0.0))
    inertia = tuple(per_in) if per_in is not None else (tuple(args.inertia) if args.inertia is not None else None)
    return float(mass), com, inertia


def cmd_set(client: PayloadClient, args: argparse.Namespace) -> int:
    # preset 优先,没给 preset 才看 target/mass/com
    if args.preset:
        if args.preset not in PRESETS:
            print(f"未知 preset: {args.preset};可用: {sorted(PRESETS.keys())}", file=sys.stderr)
            return 2
        req = build_set_req_from_preset(args.preset)
        print(f"→ SetPayload preset={args.preset}", file=sys.stderr)
    else:
        if not args.target:
            print("--preset 或 --target 至少给一个", file=sys.stderr)
            return 2

        if args.target == "left":
            lm, lc, li = _resolve_side_args(args, "left")
            if lm is None:
                print("target=left 时请指定 --left-mass 或 -m/--mass,或用 --clear", file=sys.stderr)
                return 2
            req = build_set_req_from_spec(left=(lm, lc, li))
        elif args.target == "right":
            rm, rc, ri = _resolve_side_args(args, "right")
            if rm is None:
                print("target=right 时请指定 --right-mass 或 -m/--mass,或用 --clear", file=sys.stderr)
                return 2
            req = build_set_req_from_spec(right=(rm, rc, ri))
        else:  # both
            lm, lc, li = _resolve_side_args(args, "left")
            rm, rc, ri = _resolve_side_args(args, "right")
            if lm is None or rm is None:
                print("target=both 时左右都要有 mass:-m 共享,或 --left-mass/--right-mass 分开,或 --clear", file=sys.stderr)
                return 2
            req = build_set_req_from_spec(left=(lm, lc, li), right=(rm, rc, ri))

        print(f"→ SetPayload target={args.target} clear={args.clear}", file=sys.stderr)

    if args.dry_run:
        print("(dry-run,未下发)", file=sys.stderr)
        return 0

    resp = client.set(req, timeout=args.timeout)
    print(f"← result={resp.result} reason={resp.reason!r} uuid={resp.uuid!r}", file=sys.stderr)
    if resp.result != 0:
        return 1

    if args.verify:
        print("→ 回读核对 …", file=sys.stderr)
        g = client.get(timeout=args.timeout)
        print_get_response_text(g)

    return 0


# =============================================================================
# subcommand: stress
# =============================================================================
_INTERRUPTED = False


def _install_sigint():
    def _handler(_signum, _frame):
        global _INTERRUPTED
        _INTERRUPTED = True
        print("\n[stress] 捕获到 Ctrl-C,正在收尾 …", file=sys.stderr)
    signal.signal(signal.SIGINT, _handler)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class _Stats:
    def __init__(self) -> None:
        self.samples: Dict[str, List[float]] = {"set": [], "get": []}
        self.fails: Dict[str, int] = {"set": 0, "get": 0}
        self.start_ts: float = time.time()

    def record(self, kind: str, latency_s: float, ok: bool) -> None:
        self.samples[kind].append(latency_s * 1000.0)
        if not ok:
            self.fails[kind] += 1

    def total(self) -> int:
        return sum(len(v) for v in self.samples.values())

    def window_report(self, window_start_total: int, window_start_time: float) -> str:
        cur_total = self.total()
        n = cur_total - window_start_total
        dt = time.time() - window_start_time
        if n == 0 or dt <= 0:
            return f"(window empty, total={cur_total})"
        qps = n / dt
        tail = []
        for lst in self.samples.values():
            tail.extend(lst[-min(n, len(lst)):])
        tail.sort()
        p50 = _percentile(tail, 50)
        p95 = _percentile(tail, 95)
        fails = sum(self.fails.values())
        return f"n={n} qps={qps:.1f} p50={p50:.2f}ms p95={p95:.2f}ms cum_fail={fails}"

    def final_report(self) -> str:
        lines = []
        elapsed = time.time() - self.start_ts
        total = self.total()
        total_fail = sum(self.fails.values())
        overall_qps = total / elapsed if elapsed > 0 else 0.0
        lines.append(f"\n==== 压测总结 ====")
        lines.append(f"总耗时: {elapsed:.2f}s   总请求: {total}   总失败: {total_fail}   总 QPS: {overall_qps:.1f}")
        for kind, lst in self.samples.items():
            n = len(lst)
            if n == 0:
                lines.append(f"[{kind}] (未发)")
                continue
            fails = self.fails[kind]
            s = sorted(lst)
            lines.append(
                f"[{kind}] n={n} fail={fails} "
                f"min={min(s):.2f}ms p50={_percentile(s,50):.2f}ms "
                f"p95={_percentile(s,95):.2f}ms p99={_percentile(s,99):.2f}ms "
                f"max={max(s):.2f}ms"
            )
        return "\n".join(lines)


def cmd_stress(client: PayloadClient, args: argparse.Namespace) -> int:
    if args.iters <= 0:
        print("--iters 必须 > 0", file=sys.stderr)
        return 2

    presets = args.preset or []
    if args.mode in ("set", "mixed") and not presets:
        print(f"--mode {args.mode} 需要至少一个 --preset", file=sys.stderr)
        return 2
    for p in presets:
        if p not in PRESETS:
            print(f"未知 preset: {p};可用: {sorted(PRESETS.keys())}", file=sys.stderr)
            return 2

    # 预构造 SetRequest,避免每次 fill 消耗压测计时
    set_req_cache: List[Tuple[str, SetPayloadRequest]] = [
        (name, build_set_req_from_preset(name)) for name in presets
    ]

    stats = _Stats()
    _install_sigint()

    window_start_total = 0
    window_start_time = time.time()

    def _do_set(i: int) -> None:
        name, base_req = set_req_cache[i % len(set_req_cache)]
        req = SetPayloadRequest()
        req.CopyFrom(base_req)
        t0 = time.time()
        ok = True
        reason = ""
        try:
            resp = client.set(req, timeout=args.timeout)
            ok = (resp.result == 0)
            if not ok:
                reason = resp.reason
        except Exception as e:
            ok = False
            reason = f"exception: {e!r}"
        stats.record("set", time.time() - t0, ok)
        if not ok:
            print(f"[stress] SET #{i} preset={name} FAIL reason={reason!r}", file=sys.stderr)

    def _do_get(i: int) -> None:
        t0 = time.time()
        ok = True
        reason = ""
        try:
            resp = client.get(timeout=args.timeout)
            ok = (resp.result == 0)
            if not ok:
                reason = resp.reason
        except Exception as e:
            ok = False
            reason = f"exception: {e!r}"
        stats.record("get", time.time() - t0, ok)
        if not ok:
            print(f"[stress] GET #{i} FAIL reason={reason!r}", file=sys.stderr)

    mixed_ratio = max(0.0, min(1.0, args.mixed_set_ratio))

    print(
        f"[stress] start mode={args.mode} iters={args.iters} "
        f"presets={presets or '-'} interval={args.interval}s report_every={args.report_every}",
        file=sys.stderr,
    )

    for i in range(args.iters):
        if _INTERRUPTED:
            break

        if args.mode == "set":
            _do_set(i)
        elif args.mode == "get":
            _do_get(i)
        else:  # mixed
            if mixed_ratio <= 0.0:
                _do_get(i)
            elif mixed_ratio >= 1.0:
                _do_set(i)
            else:
                set_prev = math.floor(i * mixed_ratio)
                set_now = math.floor((i + 1) * mixed_ratio)
                if set_now > set_prev:
                    _do_set(i)
                else:
                    _do_get(i)

        if args.interval > 0:
            time.sleep(args.interval)

        if stats.total() - window_start_total >= args.report_every:
            print(
                f"[stress] progress {stats.total()}/{args.iters} | "
                f"{stats.window_report(window_start_total, window_start_time)}",
                file=sys.stderr,
            )
            window_start_total = stats.total()
            window_start_time = time.time()

    print(stats.final_report(), file=sys.stderr)
    total_fail = sum(stats.fails.values())
    return 0 if total_fail == 0 else 1


# =============================================================================
# CLI
# =============================================================================
def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--timeout", type=float, default=5.0, help="等待响应超时(秒)")
    p.add_argument("--node-name", type=str, default="payload_gdk")
    p.add_argument("--processor-name", type=str, default="payload_gdk")
    p.add_argument("--compact-json", action="store_true", help="JSON 单行")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="payload_gdk",
        description="SetPayload / GetPayload 整合 + 循环压测工具。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="详细示例见文件顶部 docstring。",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    # get
    pg = sub.add_parser("get", help="查询两臂当前虚拟 payload")
    _add_common_args(pg)
    pg.add_argument("--format", choices=("json", "text", "both"), default="text")

    # set
    ps = sub.add_parser("set", help="下发一次 payload")
    _add_common_args(ps)
    ps.add_argument("--preset", choices=list(PRESETS.keys()),
                    help="使用内置 preset (优先于 --target)")
    ps.add_argument("-t", "--target", choices=("left", "right", "both"),
                    help="SetPayload 目标 (未给 --preset 时必填)")
    ps.add_argument("--clear", action="store_true", help="清除目标侧 (mass=0)")
    ps.add_argument("-m", "--mass", type=float, default=None, help="负载质量 [kg]")
    ps.add_argument("-c", "--com", type=float, nargs=3, default=None,
                    metavar=("X", "Y", "Z"), help="质心 [m] (arm_{l,r}_end_link 坐标系)")
    ps.add_argument("-i", "--inertia", type=float, nargs=9, default=None,
                    metavar=("Ixx", "Ixy", "Ixz", "Iyx", "Iyy", "Iyz", "Izx", "Izy", "Izz"),
                    help="3x3 惯性行优先 [kg·m²];不填 → 服务端默认 diag(1,1,1)")
    ps.add_argument("--left-mass", type=float, default=None)
    ps.add_argument("--left-com", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ps.add_argument("--left-inertia", type=float, nargs=9, default=None,
                    metavar=("Ixx", "Ixy", "Ixz", "Iyx", "Iyy", "Iyz", "Izx", "Izy", "Izz"))
    ps.add_argument("--right-mass", type=float, default=None)
    ps.add_argument("--right-com", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ps.add_argument("--right-inertia", type=float, nargs=9, default=None,
                    metavar=("Ixx", "Ixy", "Ixz", "Iyx", "Iyy", "Iyz", "Izx", "Izy", "Izz"))
    ps.add_argument("--dry-run", action="store_true", help="只打印不下发")
    ps.add_argument("--verify", action="store_true", help="Set 后立刻 Get 一次并打印")

    # stress
    pt = sub.add_parser("stress", help="循环压测")
    _add_common_args(pt)
    pt.add_argument("--mode", choices=("set", "get", "mixed"), required=True)
    pt.add_argument("--iters", type=int, required=True, help="总迭代次数")
    pt.add_argument("--preset", action="append",
                    help="set/mixed 模式下的 preset,可重复 (按顺序 round-robin)")
    pt.add_argument("--interval", type=float, default=0.0,
                    help="相邻 RPC 之间 sleep 秒数 (0 = 全速)")
    pt.add_argument("--report-every", type=int, default=200,
                    help="每 N 次打印一次窗口统计")
    pt.add_argument("--mixed-set-ratio", type=float, default=0.5,
                    help="mixed 模式下 set 占比 (0..1)")

    args = parser.parse_args()

    _dds_init_if_available(args.processor_name)
    try:
        client = PayloadClient(node_name=args.node_name)
        if args.subcmd == "get":
            return cmd_get(client, args)
        if args.subcmd == "set":
            return cmd_set(client, args)
        if args.subcmd == "stress":
            return cmd_stress(client, args)
        parser.error(f"未知子命令: {args.subcmd}")
        return 2
    finally:
        _dds_shutdown_if_available()


if __name__ == "__main__":
    raise SystemExit(main())
