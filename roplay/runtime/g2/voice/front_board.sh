#!/bin/bash
# On the voice board (root, via adb from the Thor): start | stop | status the audio front-end.
# One-time setup (board has internet):
#   pip3 install --target /agibot/data/roplay/pylib_tfl tflite-runtime==2.14.0 "numpy<2" onnxruntime
#   models/: dtln_aec_128_{1,2}.tflite (github.com/breizhn/DTLN-aec, MIT), silero_vad.onnx (silero-vad, MIT)
# Deploy code: tar the roplay package into /agibot/data/roplay/src (see docs/g2_robot.md).
# Start warm: copy the Thor's learned beam/echo model, /data/roplay/mvdr_state.npz, to
# /agibot/data/roplay/mvdr_state.npz (from zero the echo canceller needs ~4 s of robot speech).
cd /agibot/data/roplay || exit 1
stop() { [ -f front.pid ] && kill "$(cat front.pid)" 2>/dev/null; rm -f front.pid; }
case "${1:-start}" in
  start)
    stop; sleep 1
    source /opt/ros/humble/setup.bash
    source /agibot/software/hal_audio/share/aimdk_msgs/local_setup.bash
    export ROS_DOMAIN_ID=4 ROS_DISCOVERY_SERVER=10.42.1.101:11811 ROS_SUPER_CLIENT=TRUE RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export PYTHONPATH=/agibot/data/roplay/pylib_tfl:/agibot/data/roplay/src:$PYTHONPATH OMP_NUM_THREADS=1  # keep ROS's path (rclpy)
    # crash output only; the rotating log is front.log
    nohup python3 -u -m roplay.runtime.g2.voice.front_board "${@:2}" > front.out 2>&1 &
    echo $! > front.pid; sleep 5; tail -5 front.log ;;
  stop) stop ;;
  status) [ -f front.pid ] && ps -p "$(cat front.pid)" -o pid,etime,%cpu,rss,cmd; tail -5 front.log ;;
esac
