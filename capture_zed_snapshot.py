#!/usr/bin/env python3
"""
ZED Camera Snapshot Capture Tool

Captures a single frame from ZED camera topics and saves them in portable formats:
- RGB image -> PNG
- Point cloud -> PCD (Point Cloud Data)
- Depth image -> PNG (16-bit)

Usage: python3 capture_zed_snapshot.py [output_directory]
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
import numpy as np
import sensor_msgs_py.point_cloud2 as pc2
import os
import sys
from datetime import datetime
import struct


class SnapshotCapture(Node):
    def __init__(self, output_dir):
        super().__init__('zed_snapshot_capture')
        
        # Create subdirectory with date_hour format
        now = datetime.now()
        date_hour_subdir = now.strftime("%Y%m%d_%H")
        self.output_dir = os.path.join(output_dir, date_hour_subdir)
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Flags to track what we've captured
        self.rgb_captured = False
        self.depth_captured = False
        self.pointcloud_captured = False
        
        # Data storage
        self.rgb_image = None
        self.depth_image = None
        self.pointcloud_data = None
        
        # Create timestamp for filenames
        self.timestamp = now.strftime("%Y%m%d_%H%M%S")
        
        # Create subscribers
        self.get_logger().info('Creating subscribers...')
        self.rgb_sub = self.create_subscription(
            Image,
            '/zed/zed_node/rgb/color/rect/image',
            self.rgb_callback,
            10
        )
        
        self.depth_sub = self.create_subscription(
            Image,
            '/zed/zed_node/depth/depth_registered',
            self.depth_callback,
            10
        )
        
        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/zed/zed_node/point_cloud/cloud_registered',
            self.pointcloud_callback,
            10
        )
        
        self.get_logger().info(f'Waiting for messages on ZED topics...')
        self.get_logger().info(f'Output directory: {self.output_dir}')
    
    def ros_image_to_numpy(self, msg):
        """Convert ROS Image message to NumPy array without cv_bridge"""
        dtype = np.uint8
        if msg.encoding == '32FC1':
            dtype = np.float32
        elif msg.encoding == '16UC1':
            dtype = np.uint16
        elif msg.encoding in ['bgr8', 'rgb8', 'bgra8', 'rgba8']:
            dtype = np.uint8
        
        # Convert bytes to numpy array
        img_array = np.frombuffer(msg.data, dtype=dtype)
        
        # Reshape based on image dimensions
        if msg.encoding in ['bgr8', 'rgb8']:
            img_array = img_array.reshape((msg.height, msg.width, 3))
        elif msg.encoding in ['bgra8', 'rgba8']:
            img_array = img_array.reshape((msg.height, msg.width, 4))
        else:
            img_array = img_array.reshape((msg.height, msg.width))
        
        return img_array
    
    def rgb_callback(self, msg):
        if not self.rgb_captured:
            self.get_logger().info('Received RGB image')
            self.rgb_image = self.ros_image_to_numpy(msg)
            # Convert RGBA/BGRA to RGB/BGR by removing alpha channel
            if msg.encoding in ['bgra8', 'rgba8']:
                self.rgb_image = self.rgb_image[:, :, :3]  # Remove alpha channel
            # Convert RGB to BGR for saving (if needed)
            if msg.encoding in ['rgb8', 'rgba8']:
                self.rgb_image = self.rgb_image[:, :, ::-1]  # RGB to BGR
            self.rgb_captured = True
            self.check_completion()
    
    def depth_callback(self, msg):
        if not self.depth_captured:
            self.get_logger().info('Received depth image')
            self.depth_image = self.ros_image_to_numpy(msg)
            self.depth_captured = True
            self.check_completion()
    
    def pointcloud_callback(self, msg):
        if not self.pointcloud_captured:
            self.get_logger().info('Received point cloud')
            self.pointcloud_data = msg
            self.pointcloud_captured = True
            self.check_completion()
    
    def check_completion(self):
        if self.rgb_captured and self.depth_captured and self.pointcloud_captured:
            self.get_logger().info('All data captured! Saving files...')
            self.save_data()
            rclpy.shutdown()
    
    def save_data(self):
        try:
            # Import PIL for saving images (works with NumPy 2.x)
            from PIL import Image as PILImage
        except ImportError:
            self.get_logger().error('PIL/Pillow not found. Installing...')
            import subprocess
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--user', 'Pillow'])
            from PIL import Image as PILImage
        
        # Save RGB image as PNG
        rgb_filename = os.path.join(self.output_dir, f'rgb_{self.timestamp}.png')
        rgb_pil = PILImage.fromarray(self.rgb_image[:, :, ::-1])  # BGR to RGB for PIL
        rgb_pil.save(rgb_filename)
        self.get_logger().info(f'Saved RGB image: {rgb_filename}')
        
        # Save depth image as 16-bit PNG (convert from float to mm)
        # Handle NaN and inf values
        depth_clean = np.copy(self.depth_image)
        depth_clean[~np.isfinite(depth_clean)] = 0  # Set NaN/inf to 0
        depth_mm = (depth_clean * 1000).astype(np.uint16)
        depth_filename = os.path.join(self.output_dir, f'depth_{self.timestamp}.png')
        depth_pil = PILImage.fromarray(depth_mm, mode='I;16')
        depth_pil.save(depth_filename)
        self.get_logger().info(f'Saved depth image (16-bit PNG, raw values in mm): {depth_filename}')
        
        # Save normalized depth visualization (8-bit, easier to view)
        depth_viz_filename = os.path.join(self.output_dir, f'depth_{self.timestamp}_viz.png')
        # Normalize to 0-255 for visualization
        depth_valid = depth_clean[depth_clean > 0]
        if len(depth_valid) > 0:
            min_depth = np.min(depth_valid)
            max_depth = np.max(depth_valid)
            depth_normalized = np.zeros_like(depth_clean)
            mask = depth_clean > 0
            depth_normalized[mask] = ((depth_clean[mask] - min_depth) / (max_depth - min_depth) * 255)
            depth_viz = depth_normalized.astype(np.uint8)
        else:
            depth_viz = np.zeros_like(depth_clean, dtype=np.uint8)
        depth_viz_pil = PILImage.fromarray(depth_viz)
        depth_viz_pil.save(depth_viz_filename)
        self.get_logger().info(f'Saved depth visualization (8-bit PNG, normalized): {depth_viz_filename}')
        
        # Also save depth as numpy array for exact values
        depth_npy_filename = os.path.join(self.output_dir, f'depth_{self.timestamp}.npy')
        np.save(depth_npy_filename, self.depth_image)
        self.get_logger().info(f'Saved depth array (NPY): {depth_npy_filename}')
        
        # Save point cloud as PCD file
        pcd_filename = os.path.join(self.output_dir, f'pointcloud_{self.timestamp}.pcd')
        self.save_pointcloud_as_pcd(self.pointcloud_data, pcd_filename)
        self.get_logger().info(f'Saved point cloud: {pcd_filename}')
        
        self.get_logger().info('=' * 60)
        self.get_logger().info('SNAPSHOT CAPTURE COMPLETE!')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'Files saved to: {self.output_dir}')
        self.get_logger().info(f'  - RGB: {os.path.basename(rgb_filename)}')
        self.get_logger().info(f'  - Depth (16-bit, raw mm): {os.path.basename(depth_filename)}')
        self.get_logger().info(f'  - Depth (8-bit, viz): {os.path.basename(depth_viz_filename)}')
        self.get_logger().info(f'  - Depth (NPY): {os.path.basename(depth_npy_filename)}')
        self.get_logger().info(f'  - Point Cloud: {os.path.basename(pcd_filename)}')
        self.get_logger().info('=' * 60)
    
    def save_pointcloud_as_pcd(self, cloud_msg, filename):
        """Save PointCloud2 message as PCD file"""
        # Extract points from PointCloud2 message
        points_list = []
        
        # Read points with field names
        for point in pc2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True):
            points_list.append([point[0], point[1], point[2]])
        
        if len(points_list) == 0:
            self.get_logger().warn('No valid points found in point cloud')
            # Still create a valid PCD file with at least one point
            points = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        else:
            points = np.array(points_list, dtype=np.float32)
            self.get_logger().info(f'Extracted {len(points)} points from point cloud')
        
        # Write PCD file
        with open(filename, 'w') as f:
            # PCD header
            f.write('# .PCD v0.7 - Point Cloud Data file format\n')
            f.write('VERSION 0.7\n')
            f.write('FIELDS x y z\n')
            f.write('SIZE 4 4 4\n')
            f.write('TYPE F F F\n')
            f.write('COUNT 1 1 1\n')
            f.write(f'WIDTH {len(points)}\n')
            f.write('HEIGHT 1\n')
            f.write('VIEWPOINT 0 0 0 1 0 0 0\n')
            f.write(f'POINTS {len(points)}\n')
            f.write('DATA ascii\n')
            
            # Write points
            for point in points:
                f.write(f'{point[0]} {point[1]} {point[2]}\n')


def main(args=None):
    # Get output directory from command line or use default
    if len(sys.argv) > 1:
        output_dir = sys.argv[1]
    else:
        output_dir = os.path.join(os.getcwd(), 'zed_snapshots')
    
    # Create base output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    rclpy.init(args=args)
    
    exit_code = 0
    try:
        node = SnapshotCapture(output_dir)
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\nSnapshot capture interrupted by user')
        exit_code = 1
    except Exception as e:
        print(f'\nError during snapshot capture: {e}')
        exit_code = 1
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    
    sys.exit(exit_code)


if __name__ == '__main__':
    main()

