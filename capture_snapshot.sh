#!/bin/bash
# ZED Camera Snapshot Capture Script
# 
# This script captures a single frame from the ZED camera topics and saves them
# in portable formats that can be easily used in MATLAB, Python, etc.
#
# Usage: ./capture_snapshot.sh [output_directory]
#
# If no output directory is specified, snapshots will be saved to ./zed_snapshots/

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Default output directory
OUTPUT_DIR="${1:-$SCRIPT_DIR/zed_snapshots}"

echo "========================================"
echo "ZED Camera Snapshot Capture"
echo "========================================"
echo "Output directory: $OUTPUT_DIR"
echo ""
echo "Make sure the ZED camera node is running!"
echo "Waiting for camera topics..."
echo ""

# Source ROS2 environment if not already sourced
if [ -z "$ROS_DISTRO" ]; then
    echo "Sourcing ROS2 environment..."
    source /opt/ros/humble/setup.bash
fi

# Run the Python script
python3 "$SCRIPT_DIR/capture_zed_snapshot.py" "$OUTPUT_DIR"

# Check if the script succeeded
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Snapshot capture completed successfully!"
    echo ""
    echo "To view the files:"
    echo "  RGB image:     eog $OUTPUT_DIR/rgb_*.png"
    echo "  Depth image:   eog $OUTPUT_DIR/depth_*.png"
    echo "  Point cloud:   pcl_viewer $OUTPUT_DIR/pointcloud_*.pcd"
    echo ""
    echo "To use in Python:"
    echo "  import cv2"
    echo "  import numpy as np"
    echo "  rgb = cv2.imread('$OUTPUT_DIR/rgb_*.png')"
    echo "  depth = np.load('$OUTPUT_DIR/depth_*.npy')"
    echo ""
    echo "To use in MATLAB:"
    echo "  rgb = imread('$OUTPUT_DIR/rgb_*.png');"
    echo "  depth_png = imread('$OUTPUT_DIR/depth_*.png');  % in mm"
    echo "  pcl = pcread('$OUTPUT_DIR/pointcloud_*.pcd');"
else
    echo ""
    echo "✗ Snapshot capture failed!"
    echo "Make sure the ZED camera node is running with:"
    echo "  ros2 launch zed_display_rviz2 display_zed_cam.launch.py camera_model:=zed2i"
fi
