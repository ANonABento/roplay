"""Get or set the vendor agent's properties, mainly its run mode:

    normal      vendor assistant + its ASR (default)
    only_voice  vendor assistant off; noise-reduced, echo-cancelled mic audio is published on
                /agent/process_audio_output (16 kHz mono PCM16, VAD-flagged) -- what our bridge reads
    no_voice    agent fully off, no audio at all

Per AgiBot's AimDK docs a new run mode applies only after the agent (or robot) restarts, and
the set call answers status UNKNOWN even on success -- confirm with `get` after the restart.

    python3 agent_mode.py get
    python3 agent_mode.py set only_voice
Despite the name, run it ON THE THOR: from the voice board the agent's services are discovered
but never answer. On the Thor (ROS 2 kilted + the GDK's DDS profile):
    source /opt/ros/kilted/setup.bash; source ~/app/env.sh ~/app
    source ~/app/share/aimdk_msgs/local_setup.bash; export ROS_DOMAIN_ID=4 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    python3 agent_mode.py set only_voice
    adb -s 10.42.0.111:5555 shell systemctl restart agibot-agent.service    # ~30 s
    python3 agent_mode.py get          # run_mode = 'only_voice' (verified 2026-11-28)
"""

import sys
import time

import rclpy
from aimdk_msgs.msg import AgentPropertiesValue, AgentPropertyIdType
from aimdk_msgs.srv import GetAgentPropertiesRequest, SetAgentPropertiesRequest

NAMES = {1: "language", 2: "run_mode", 3: "greet", 4: "head_follow", 5: "duplex_timeout"}
GET = "/aimdk_5Fmsgs/srv/GetAgentPropertiesRequest"
SET = "/aimdk_5Fmsgs/srv/SetAgentPropertiesRequest"


def call(node, srv, name, req, timeout=20.0):
    cli = node.create_client(srv, name)
    if not cli.wait_for_service(timeout_sec=timeout):
        raise SystemExit(f"service {name} not available")
    fut = cli.call_async(req)
    t0 = time.time()
    while not fut.done() and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.2)
    if not fut.done():
        raise SystemExit(f"no reply from {name} in {timeout:.0f} s")
    return fut.result()


def main():
    rclpy.init()
    node = rclpy.create_node("roplay_agent_mode")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "get"
    if cmd == "get":
        req = GetAgentPropertiesRequest.Request()
        req.property_ids = [AgentPropertyIdType(value=k) for k in NAMES]
        res = call(node, GetAgentPropertiesRequest, GET, req)
        print("status", res.header.status.value, repr(res.header.message))
        for p in res.contents.properties:
            print(f"  {NAMES.get(p.key.value, p.key.value)} = {p.value!r}")
    elif cmd == "set":
        req = SetAgentPropertiesRequest.Request()
        req.contents.properties = [AgentPropertiesValue(key=AgentPropertyIdType(value=2), value=sys.argv[2])]
        res = call(node, SetAgentPropertiesRequest, SET, req)
        print("status", res.header.status.value, "code", res.header.header.code, repr(res.header.message),
              "(UNKNOWN is normal; restart the agent, then `get`)")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
