# Source on the Thor before running the voice stack:  source roplay/runtime/g2/voice/env.sh
# ROS 2 kilted + aimdk_msgs (HAL mic/speaker topics and services), then the GDK env (its DDS
# profile is what makes discovery with the voice board work), then our GPU venv.
source /opt/ros/kilted/setup.bash
source ~/app/share/aimdk_msgs/local_setup.bash
source ~/app/env.sh ~/app >/dev/null 2>&1  # pass the dir: it reads $1, which a sourcing script would leak in
export ROS_DOMAIN_ID=4 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROPLAY_DATA=${ROPLAY_DATA:-/data/roplay}
export HF_HOME=$ROPLAY_DATA/hf HF_HUB_OFFLINE=1         # weights are pre-downloaded
export CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1                 # ~/app/lib's OpenSSL lacks the legacy provider
export PATH=$ROPLAY_DATA/bin:$PATH UV_CACHE_DIR=$ROPLAY_DATA/uv-cache
source $ROPLAY_DATA/venv/bin/activate
