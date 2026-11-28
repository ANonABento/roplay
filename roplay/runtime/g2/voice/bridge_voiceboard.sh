#!/bin/bash
# On the voice board (root, via adb from the Thor): start | stop | status the mic bridge.
#   adb -s 10.42.0.111:5555 push wire.py bridge_voiceboard.py bridge_voiceboard.sh /agibot/data/roplay/
#   adb -s 10.42.0.111:5555 shell bash /agibot/data/roplay/bridge_voiceboard.sh start
cd /agibot/data/roplay || exit 1
stop() { [ -f bridge.pid ] && kill "$(cat bridge.pid)" 2>/dev/null; rm -f bridge.pid; }
case "${1:-start}" in
  start)
    stop; sleep 1
    source /opt/ros/humble/setup.bash
    source /agibot/software/hal_audio/share/aimdk_msgs/local_setup.bash
    # SUPER_CLIENT is required: as a plain discovery client the node matches nothing and gets 0 msgs
    export ROS_DOMAIN_ID=4 ROS_DISCOVERY_SERVER=10.42.1.101:11811 ROS_SUPER_CLIENT=TRUE RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    nohup python3 -u bridge_voiceboard.py "${@:2}" > bridge.log 2>&1 &
    echo $! > bridge.pid; sleep 4; tail -5 bridge.log ;;
  stop) stop ;;
  status) [ -f bridge.pid ] && ps -p "$(cat bridge.pid)" -o pid,etime,cmd; tail -5 bridge.log ;;
esac
