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
MANHATTAN="true"
CONTROLLER_TYPE="p_controller"

# Argument parsing
for arg in "$@"; do
    if [ "$arg" == "manual" ]; then
        ENABLE_SM="false"
    elif [ "$arg" == "no-manhattan" ]; then
        MANHATTAN="false"
    elif [ "$arg" == "p_controller" ]; then
        CONTROLLER_TYPE="p_controller"
    elif [ "$arg" == "impedance_controller" ]; then
        CONTROLLER_TYPE="impedance_controller"
    elif [[ "$arg" == "controller="* ]]; then
        CONTROLLER_TYPE="${arg#*=}"
    elif [ "$arg" == "help" ] || [ "$arg" == "-h" ]; then
        echo "Usage: ./start.sh [manual] [no-manhattan] [controller_type]"
        echo "  manual: Disable automated sequence, enable click-to-move State Machine"
        echo "  no-manhattan: Disable one-axis-at-a-time movement"
        echo "  p_controller / impedance_controller: Select controller type"
        exit 0
    else
        echo "Unknown argument: $arg"
        echo "Valid arguments: manual, no-manhattan, p_controller, impedance_controller, help"
        exit 1
    fi
done

if [ "$ENABLE_SM" == "true" ]; then
    echo "Starting in AUTOMATIC mode (State Machine ENABLED, Click-to-Move BLOCKED in fri_node)"
    echo "Use './start.sh manual' to enable click-to-move state machine"
else
    echo "Starting in MANUAL mode (Automated sequence DISABLED, Click-to-Move State Machine ENABLED)"
fi

if [ "$MANHATTAN" == "true" ]; then
    echo "Manhattan path ENABLED"
else
    echo "Manhattan path DISABLED"
fi

echo "Controller Type: $CONTROLLER_TYPE"

# Launch the system
ros2 launch wpg_control system.launch.py enable_sm:=$ENABLE_SM manhattan:=$MANHATTAN controller_type:=$CONTROLLER_TYPE
