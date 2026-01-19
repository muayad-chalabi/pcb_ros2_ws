#!/bin/bash
# Start script for WPG ROS2 System

# Get the directory of this script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

#ensure the connection to gripper is correctly routed
sudo route add 172.31.1.250 gw 172.31.1.200


# Source ROS2 and workspace setup
source /opt/ros/humble/setup.bash
source "$DIR/install/setup.bash"

echo "Starting WPG ROS2 System..."
echo "Launching: Gripper Driver, State Machine, and FRI Node"


# Launch the system
# Launch ArUco localization in background
# ros2 launch zed_aruco_localization zed_aruco_loc.launch.py camera_model:=zed2i gravity_alignment:=true rviz:=false &
# ARUCO_PID=$!

#  # Function to cleanup background process on exit
#  cleanup() {
#      echo "Stopping ArUco node..."
#      kill $ARUCO_PID
#  }
#  trap cleanup EXIT


# Check for "manual" argument
ENABLE_SM="true"
if [ "$1" == "manual" ]; then
    echo "Starting in MANUAL mode (State Machine DISABLED, Click-to-Move ENABLED)"
    ENABLE_SM="false"
else
    echo "Starting in AUTOMATIC mode (State Machine ENABLED, Click-to-Move BLOCKED)"
    echo "Use './start.sh manual' to enable click-to-move"
fi

# Launch the system
ros2 launch wpg_control system.launch.py enable_sm:=$ENABLE_SM
