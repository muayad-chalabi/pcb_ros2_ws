#!/usr/bin/env python3
"""
ZED Camera Node - Publishes images, depth data, and point cloud from ZED 2i camera
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header
from geometry_msgs.msg import TransformStamped
from cv_bridge import CvBridge
import numpy as np
import struct

# TF2 imports for broadcasting transforms
from tf2_ros import TransformBroadcaster

try:
    import pyzed.sl as sl
except ImportError:
    print("Error: pyzed not found. Please install ZED SDK and pyzed")
    print("See: https://www.stereolabs.com/developers/release/")
    sl = None


class ZEDCameraNode(Node):
    def __init__(self):
        super().__init__('zed_camera_node')
        
        # Declare parameters
        self.declare_parameter('depth_mode', 'NEURAL_PLUS')
        self.declare_parameter('frame_rate', 30)
        self.declare_parameter('depth_min_distance', 0.2)
        self.declare_parameter('coordinate_units', 'METER')
        
        # Get parameters
        depth_mode_str = self.get_parameter('depth_mode').value
        self.frame_rate = self.get_parameter('frame_rate').value
        depth_min = self.get_parameter('depth_min_distance').value
        units_str = self.get_parameter('coordinate_units').value
        
        # Publishers
        self.image_pub = self.create_publisher(Image, '/zed/left/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/zed/left/depth', 10)
        self.camera_info_pub = self.create_publisher(CameraInfo, '/zed/left/camera_info', 10)
        self.pointcloud_pub = self.create_publisher(PointCloud2, '/zed/point_cloud', 10)
        
        # TF broadcaster for camera position
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Initialize ZED camera
        if sl is None:
            self.get_logger().error('pyzed module not available!')
            return
        
        self.zed = sl.Camera()
        init_params = sl.InitParameters()
        
        # Set depth mode
        depth_modes = {
            'NEURAL_PLUS': sl.DEPTH_MODE.NEURAL_PLUS,
            'NEURAL': sl.DEPTH_MODE.NEURAL,
            'ULTRA': sl.DEPTH_MODE.ULTRA,
            'QUALITY': sl.DEPTH_MODE.QUALITY,
            'PERFORMANCE': sl.DEPTH_MODE.PERFORMANCE
        }
        init_params.depth_mode = depth_modes.get(depth_mode_str, sl.DEPTH_MODE.NEURAL_PLUS)
        
        # Set coordinate units
        units = {
            'METER': sl.UNIT.METER,
            'CENTIMETER': sl.UNIT.CENTIMETER,
            'MILLIMETER': sl.UNIT.MILLIMETER
        }
        init_params.coordinate_units = units.get(units_str, sl.UNIT.METER)
        
        init_params.sdk_verbose = 1
        init_params.depth_minimum_distance = depth_min
        
        # Open camera
        status = self.zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            self.get_logger().error(f'Failed to open ZED camera: {status}')
            return
        
        self.get_logger().info('ZED camera opened successfully')
        
        # Get camera information
        cam_info = self.zed.get_camera_information()
        self.calibration_params = cam_info.camera_configuration.calibration_parameters
        
        # Create camera info message
        self.camera_info_msg = self.create_camera_info_msg()
        
        # Runtime parameters
        self.runtime_params = sl.RuntimeParameters()
        
        # ZED Mat objects for data retrieval
        self.image_zed = sl.Mat()
        self.depth_zed = sl.Mat()
        self.point_cloud_zed = sl.Mat()
        
        # Create timer for publishing at specified frame rate
        timer_period = 1.0 / self.frame_rate
        self.timer = self.create_timer(timer_period, self.publish_data)
        
        self.get_logger().info(f'Publishing at {self.frame_rate} Hz')
    
    def create_camera_info_msg(self):
        """Create CameraInfo message from ZED calibration parameters"""
        msg = CameraInfo()
        
        fx = self.calibration_params.left_cam.fx
        fy = self.calibration_params.left_cam.fy
        cx = self.calibration_params.left_cam.cx
        cy = self.calibration_params.left_cam.cy
        
        msg.k = [fx, 0.0, cx,
                 0.0, fy, cy,
                 0.0, 0.0, 1.0]
        
        msg.d = list(self.calibration_params.left_cam.disto)
        
        msg.p = [fx, 0.0, cx, 0.0,
                 0.0, fy, cy, 0.0,
                 0.0, 0.0, 1.0, 0.0]
        
        # Resolution
        resolution = self.zed.get_camera_information().camera_configuration.resolution
        msg.width = resolution.width
        msg.height = resolution.height
        
        msg.distortion_model = "plumb_bob"
        
        return msg
    
    def publish_data(self):
        """Grab and publish camera data"""
        if self.zed.grab(self.runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Get timestamp
            timestamp = self.zed.get_timestamp(sl.TIME_REFERENCE.IMAGE)
            stamp = self.get_clock().now().to_msg()
            
            # Publish TF for camera position (default to origin for now)
            self.publish_camera_tf(stamp)
            
            # Retrieve left image
            self.zed.retrieve_image(self.image_zed, sl.VIEW.LEFT)
            image_data = self.image_zed.get_data()
            
            # Convert RGBA to RGB if needed
            if image_data.shape[2] == 4:
                import cv2
                image_data = cv2.cvtColor(image_data, cv2.COLOR_RGBA2RGB)
            
            # Convert to ROS Image message
            image_msg = self.bridge.cv2_to_imgmsg(image_data, encoding='rgb8')
            image_msg.header.stamp = stamp
            image_msg.header.frame_id = 'zed_left_camera_frame'
            
            # Retrieve depth map (16-bit, in mm)
            self.zed.retrieve_measure(self.depth_zed, sl.MEASURE.DEPTH_U16_MM)
            depth_data = self.depth_zed.get_data()
            
            # Convert to ROS Image message
            depth_msg = self.bridge.cv2_to_imgmsg(depth_data, encoding='16UC1')
            depth_msg.header.stamp = stamp
            depth_msg.header.frame_id = 'zed_left_camera_frame'
            
            # Retrieve point cloud
            self.zed.retrieve_measure(self.point_cloud_zed, sl.MEASURE.XYZRGBA)
            point_cloud_msg = self.create_pointcloud2_msg(self.point_cloud_zed, stamp)
            
            # Update camera info timestamp
            self.camera_info_msg.header.stamp = stamp
            self.camera_info_msg.header.frame_id = 'zed_left_camera_frame'
            
            # Publish
            self.image_pub.publish(image_msg)
            self.depth_pub.publish(depth_msg)
            self.camera_info_pub.publish(self.camera_info_msg)
            self.pointcloud_pub.publish(point_cloud_msg)
    
    def publish_camera_tf(self, stamp):
        """Publish TF transform for camera position"""
        # Create transform from world to camera
        t = TransformStamped()
        
        t.header.stamp = stamp
        t.header.frame_id = 'world'
        t.child_frame_id = 'zed_camera_base'
        
        # Default position at origin (will be updated by FRI node later)
        # TODO: Subscribe to robot pose from FRI node
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        
        # No rotation (identity quaternion)
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        
        self.tf_broadcaster.sendTransform(t)
        
        # Also publish transform from camera_base to camera_frame
        t2 = TransformStamped()
        t2.header.stamp = stamp
        t2.header.frame_id = 'zed_camera_base'
        t2.child_frame_id = 'zed_left_camera_frame'
        
        # Camera optical frame transformation (no offset for now)
        t2.transform.translation.x = 0.0
        t2.transform.translation.y = 0.0
        t2.transform.translation.z = 0.0
        t2.transform.rotation.x = 0.0
        t2.transform.rotation.y = 0.0
        t2.transform.rotation.z = 0.0
        t2.transform.rotation.w = 1.0
        
        self.tf_broadcaster.sendTransform(t2)
    
    def create_pointcloud2_msg(self, point_cloud_mat, stamp):
        """Convert ZED point cloud to ROS2 PointCloud2 message"""
        # Get point cloud data
        point_cloud_data = point_cloud_mat.get_data()
        
        # point_cloud_data shape is (height, width, 4) where 4 is XYZRGBA
        height, width, _ = point_cloud_data.shape
        
        # Create PointCloud2 message
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = 'zed_left_camera_frame'
        
        msg.height = height
        msg.width = width
        msg.is_bigendian = False
        msg.is_dense = False  # Contains NaNs for invalid points
        
        # Define point cloud fields (XYZRGB)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        
        msg.point_step = 16  # 4 floats * 4 bytes
        msg.row_step = msg.point_step * width
        
        # Efficiently convert to bytes using numpy
        # ZED SDK returns float32 array where the 4th float encodes the color bits
        # We can just dump the memory directly
        msg.data = np.array(point_cloud_data, dtype=np.float32).tobytes()
        
        return msg
    
    def destroy_node(self):
        """Clean up ZED camera on shutdown"""
        if hasattr(self, 'zed'):
            self.zed.close()
            self.get_logger().info('ZED camera closed')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    
    node = ZEDCameraNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
