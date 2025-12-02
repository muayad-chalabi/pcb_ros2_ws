# ZED Camera ROS2 Package

ROS2 package for ZED 2i camera integration with YOLO-E object detection.

## Features

- **ZED Camera Node**: Publishes RGB images, depth maps, and camera calibration info
- **YOLO Detection Node**: Runs YOLO-E object detection with visual prompts support
- **Configurable**: Model paths and parameters via launch files

## Installation

### Prerequisites

1. **Install ZED SDK** (required for pyzed)
   ```bash
   # Download and install from:
   # https://www.stereolabs.com/developers/release/
   ```

2. **Verify ZED SDK installation**
   ```bash
   python3 -c "import pyzed.sl as sl; print('ZED SDK OK')"
   ```

### Build Package

The Python dependencies (opencv-python, numpy, ultralytics) will be installed automatically during the build:

```bash
cd /path/to/wpg_ros_fixed
colcon build --packages-select wpg_zed
source install/setup.bash
```

> **Note**: `pyzed` is not auto-installed because it requires the ZED SDK. If you get import errors for pyzed, install it manually:
> ```bash
> pip3 install pyzed
> ```

## Usage

### Launch Camera Only

```bash
ros2 run wpg_zed zed_camera_node
```

### Launch with YOLO Detection

```bash
ros2 launch wpg_zed zed_camera.launch.py yolo_model_path:=/path/to/yoloe-11l-seg.pt
```

### Launch Arguments

- `yolo_model_path` - Path to YOLO model (default: `yoloe-11l-seg.pt`)
- `visual_prompts_dir` - Directory for visual prompts (default: `visual_prompts`)
- `enable_detection` - Enable YOLO detection (default: `true`)
- `frame_rate` - Camera frame rate in Hz (default: `30`)
- `confidence_threshold` - Detection confidence (default: `0.5`)

## Topics Published

### Camera Node
- `/zed/left/image_raw` (sensor_msgs/Image) - RGB camera image
- `/zed/left/depth` (sensor_msgs/Image) - Depth map in mm (16-bit)
- `/zed/left/camera_info` (sensor_msgs/CameraInfo) - Camera calibration

### Detection Node
- `/yolo/detections` (vision_msgs/Detection2DArray) - Object detections
- `/yolo/annotated_image` (sensor_msgs/Image) - Image with bounding boxes

## Visualization

```bash
# View camera stream
rqt_image_view /zed/left/image_raw

# View detections
rqt_image_view /yolo/annotated_image
```

## Visual Prompts

Place your YOLO-E visual prompts in the `visual_prompts/` directory with the metadata file `prompts_metadata.json`. See original scripts for prompt management tools.
