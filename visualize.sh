#!/bin/bash
# Script to launch RViz for ZED ArUco Localization

# Get the directory of this script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Source ROS2 and workspace setup
source /opt/ros/humble/setup.bash
source "$DIR/install/setup.bash"

#ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i 


# Launch ZED camera, robot description, and RViz with local workspace config
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i &
ros2 launch wpg_zed robot_description.launch.py &
rviz2 -d "$DIR/rviz/wpg_zed.rviz"
wait # Wait for background processes on exit


# # Find the RViz config file
# SHARE_DIR=$(ros2 pkg prefix zed_aruco_localization)/share/zed_aruco_localization
# RVIZ_CONFIG="$SHARE_DIR/rviz2/aruco.rviz"

# if [ ! -f "$RVIZ_CONFIG" ]; then
#     echo "Error: RViz config file not found at $RVIZ_CONFIG"
#     exit 1
# fi

# echo "Starting RViz with configuration: $RVIZ_CONFIG"
# rviz2 -d "$RVIZ_CONFIG"
