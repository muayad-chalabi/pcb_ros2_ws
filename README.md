# PCB Gripping ROS2 Workspace

ROS2 workspace for automated PCB (Printed Circuit Board) gripping and manipulation using a Weiss Robotics gripper and ZED stereo camera.

## Overview

This workspace integrates:
- **Weiss Robotics Gripper** - Precision gripper control via FRI (Fast Research Interface)
- **ZED Stereo Camera** - 3D vision and object detection for PCB localization
- **State Machine Control** - Automated gripping workflow

## System Requirements

- **ROS2**: Humble
- **OS**: Ubuntu 22.04
- **Python**: 3.10+
- **Hardware**:
  - Weiss Robotics gripper (WSG series)
  - ZED camera (ZED2i or compatible)

## Workspace Structure

```
src/
├── wpg_driver/          # Weiss gripper low-level driver
├── wpg_fri/             # Fast Research Interface for gripper
├── wpg_control/         # High-level control and state machine
├── wpg_msgs/            # Custom ROS2 message definitions
├── wpg_zed/             # ZED camera integration
├── zed-ros2-wrapper/    # ZED ROS2 wrapper (submodule)
├── zed-ros2-examples/   # ZED examples (submodule)
└── ros2_replay_data/    # Data replay utilities
```

## Installation

### 1. Clone the Repository

```bash
git clone https://gitlab.cc-asp.fraunhofer.de/mua68945/pcb-gripping-ros2.git
cd pcb-gripping-ros2
```

### 2. Install Dependencies

```bash
# Install ROS2 Humble (if not already installed)
# Follow: https://docs.ros.org/en/humble/Installation.html

# Install ZED SDK
# Download from: https://www.stereolabs.com/developers/release/

# Install Python dependencies
pip3 install numpy pillow
```

### 3. Build the Workspace

```bash
colcon build --symlink-install
source install/setup.bash
```

## Quick Start

### 1. Launch ZED Camera

```bash
ros2 launch zed_display_rviz2 display_zed_cam.launch.py camera_model:=zed2i
```

### 2. Start Gripper Control

```bash
# Terminal 1: Start gripper driver
ros2 run wpg_driver gripper_driver_node

# Terminal 2: Start control state machine
ros2 run wpg_control state_machine
```

### 3. Capture Camera Snapshot

A utility script is provided to capture single frames from the ZED camera:

```bash
./capture_snapshot.sh
```

This saves:
- RGB image (PNG)
- Depth map (16-bit PNG + normalized visualization)
- Point cloud (PCD format)
- Depth array (NumPy .npy)

Files are organized by date/hour in `zed_snapshots/YYYYMMDD_HH/`

## Key Features

### Camera Snapshot Tool

Capture single frames from ZED camera topics for offline analysis:

```bash
./capture_snapshot.sh [output_directory]
```

**Output formats:**
- `rgb_*.png` - Color image
- `depth_*_viz.png` - Normalized depth visualization (easy to view)
- `depth_*.png` - Raw depth in millimeters (16-bit)
- `depth_*.npy` - Exact depth values in meters (NumPy array)
- `pointcloud_*.pcd` - 3D point cloud

**Use in MATLAB:**
```matlab
rgb = imread('zed_snapshots/20251217_12/rgb_*.png');
depth_mm = imread('zed_snapshots/20251217_12/depth_*.png');
pcl = pcread('zed_snapshots/20251217_12/pointcloud_*.pcd');
```

**Use in Python:**
```python
import numpy as np
from PIL import Image

rgb = Image.open('zed_snapshots/20251217_12/rgb_*.png')
depth = np.load('zed_snapshots/20251217_12/depth_*.npy')  # in meters
```

## Configuration

### ZED Camera Settings

Edit camera parameters in:
```
src/zed-ros2-wrapper/zed_wrapper/config/common_stereo.yaml
```

Key settings:
- Object detection model
- Depth confidence publishing
- Point cloud resolution

### Gripper Parameters

Configure gripper settings in the respective package config files.

## Topics

### ZED Camera
- `/zed/zed_node/rgb/color/rect/image` - Rectified RGB image
- `/zed/zed_node/depth/depth_registered` - Registered depth map
- `/zed/zed_node/point_cloud/cloud_registered` - Registered point cloud
- `/zed/zed_node/obj_det/objects` - Detected objects

### Gripper
- `/wpg/gripper/state` - Current gripper state
- `/wpg/gripper/command` - Gripper control commands

## Troubleshooting

### ZED Camera Issues

**Camera not detected:**
```bash
# Check ZED SDK installation
/usr/local/zed/tools/ZED_Diagnostic

# Verify USB connection
lsusb | grep ZED
```

**NumPy compatibility error:**
The snapshot capture tool is compatible with NumPy 2.x and uses PIL instead of cv_bridge to avoid version conflicts.

### Gripper Connection Issues

**Cannot connect to gripper:**
- Verify network connection
- Check IP address configuration
- Ensure FRI is enabled on the gripper

## Development

### Adding New Features

1. Create a new package:
   ```bash
   ros2 pkg create --build-type ament_python my_package
   ```

2. Add dependencies to `package.xml`

3. Rebuild:
   ```bash
   colcon build --packages-select my_package
   ```

## License

TODO: Add license information

## Maintainer

- Muayad Chalabi (mua68945@gitlab.cc-asp.fraunhofer.de)

## Acknowledgments

- [ZED ROS2 Wrapper](https://github.com/stereolabs/zed-ros2-wrapper)
- Weiss Robotics for gripper hardware and SDK
