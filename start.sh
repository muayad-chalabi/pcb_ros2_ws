#!/bin/bash
# Start script for WPG ROS2 System

# Get the directory of this script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Source ROS2 and workspace setup
source /opt/ros/humble/setup.bash
source "$DIR/install/setup.bash"

echo "Starting WPG ROS2 System..."
echo "Launching: Gripper Driver, State Machine, and FRI Node"

# Launch the system
ros2 launch wpg_control system.launch.py
