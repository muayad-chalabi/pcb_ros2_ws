import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from std_msgs.msg import String, Int8, Float32, Bool, Float64MultiArray
from sensor_msgs.msg import PointCloud2, JointState
from geometry_msgs.msg import Pose, WrenchStamped
import pyfri as fri
import numpy as np
import sys
import math
import threading
import traceback
from scipy.spatial.transform import Rotation as R
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PointStamped
import tf2_geometry_msgs
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory
import os
import json

# Import local modules
from wpg_fri.ik import IK
from wpg_fri.robot import load_robot
from wpg_fri.controllers import create_controller

class FRINode(Node):
    def __init__(self):
        super().__init__('fri_node')
        
        # Parameters
        self.declare_parameter('hostname', '') # Empty string = auto-discover
        self.declare_parameter('port', 30200)
        self.declare_parameter('lbr_ver', '14') # Default to Med 14, can be changed to 'iiwa14'
        
        self.hostname = self.get_parameter('hostname').get_parameter_value().string_value
        if self.hostname == '':
            self.hostname = None  # None = auto-discover robot
        self.port = self.get_parameter('port').get_parameter_value().integer_value
        self.lbr_ver = self.get_parameter('lbr_ver').get_parameter_value().string_value

        self.declare_parameter('block_manual_control', False)
        self.block_manual_control = self.get_parameter('block_manual_control').get_parameter_value().bool_value
        
        # Controller Parameters
        self.declare_parameter('controller_type', 'p_controller')
        self.controller_type = self.get_parameter('controller_type').get_parameter_value().string_value
        
        self.declare_parameter('Kp', 2.0)
        self.Kp = self.get_parameter('Kp').get_parameter_value().double_value
        
        self.declare_parameter('Kp_angular', 0.5)
        self.Kp_angular = self.get_parameter('Kp_angular').get_parameter_value().double_value

        self.declare_parameter('stiffness', 100.0)
        self.stiffness = self.get_parameter('stiffness').get_parameter_value().double_value
        
        self.declare_parameter('damping', 10.0)
        self.damping = self.get_parameter('damping').get_parameter_value().double_value
        
        self.declare_parameter('stiffness_angular', 20.0)
        self.stiffness_angular = self.get_parameter('stiffness_angular').get_parameter_value().double_value
        
        self.declare_parameter('damping_angular', 2.0)
        self.damping_angular = self.get_parameter('damping_angular').get_parameter_value().double_value
        
        
        # Target pose subscription
        self.target_pose = None
        self.subscription = self.create_subscription(
            Pose,
            '/target_pos',
            self.target_pose_callback,
            10)
        
        # Clicked point subscription (for RViz interaction)
        self.clicked_point_sub = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.clicked_point_callback,
            10)
        
        # Publisher for position reached status
        self.position_reached_pub = self.create_publisher(String, '/wpg/position_reached', 10)
        
        # Gripper width subscription
        self.gripper_width = 118.0
        self.width_sub = self.create_subscription(
            Float32,
            '/wpg/width',
            self.width_callback,
            10)
        
        # Publisher for FRI State
        self.fri_state_pub = self.create_publisher(Int8, '/wpg/fri_state', 10)


        # Publishers for feedback control:
        self.ee_pose_pub = self.create_publisher(Pose, '/wpg/ee_pose', 10)
        self.target_feedback_pub = self.create_publisher(Pose, '/wpg/target_feedback', 10)
        
        # New publisher for external torques
        self.external_torque_pub = self.create_publisher(Float64MultiArray, '/wpg/external_torques', 10)
        
        # New publisher for EE wrench
        self.ee_wrench_pub = self.create_publisher(WrenchStamped, '/wpg/ee_wrench', 10)
        # New publisher for EE wrench original
        self.ee_original_wrench_pub = self.create_publisher(WrenchStamped, '/wpg/ee_original_wrench', 10)

        # Gripped state subscription
        self.is_gripped = False
        self.gripped_sub = self.create_subscription(
            Bool,
            '/wpg/is_gripped',
            self.gripped_callback,
            10)

        # Track last FRI update time for conditional TF publishing
        self.last_fri_update_time = None

            
        # Initialize IK and Client
        self.get_logger().info(f'Initializing FRI Client for LBR Med {self.lbr_ver}...')
        self.ik = IK(self.lbr_ver)
        self.get_logger().info(f'Initializing FRI Client for LBR Med {self.lbr_ver}...')
        self.ik = IK(self.lbr_ver)
        self.client = FRIClient(self.ik, self, 
                              controller_type=self.controller_type, 
                              Kp=self.Kp, 
                              Kp_angular=self.Kp_angular,
                              stiffness=self.stiffness,
                              damping=self.damping,
                              stiffness_angular=self.stiffness_angular,
                              damping_angular=self.damping_angular)
        self.app = fri.ClientApplication(self.client)
        
        self.get_logger().info('Connecting to FRI...')
        self.success = self.app.connect(self.port, self.hostname)
        
        if not self.success:
            self.get_logger().error('Failed to connect to FRI!')
        else:
            self.get_logger().info('Connected to FRI!')
            
        self.fri_running = False
        
        # Visualization initialization

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        self.marker_publisher = self.create_publisher(MarkerArray, '/fri_markers', 10)
        self.torque_marker_publisher = self.create_publisher(MarkerArray, '/wpg/torque_markers', 10)
        
        self.current_vis_wrench = [0.0] * 6
        
        # Real-time synchronization
        self.state_lock = threading.Lock()
        self.casadi_lock = threading.Lock()
        
        # Joint State Publisher
        
        # Joint State Publisher
        self.joint_state_pub = self.create_publisher(JointState, '/joint_states', 10)
        
        # Timer for visualization (20 Hz)
        self.vis_timer = self.create_timer(0.05, self._visualization_timer_callback)
        
        # Publish static transform for camera (relative to EE)
        # Publish static transform for camera (relative to EE)
        # Assuming a known constant TF from EE to Camera
        # Example: Camera is mounted 5cm above the flange (z) and 3cm forward (x)
        t_cam = TransformStamped()
        t_cam.header.stamp = self.get_clock().now().to_msg()
        t_cam.header.frame_id = 'zed_left_camera_frame_optical' 
        t_cam.child_frame_id = 'lbr_link_ee'
        t_cam.transform.translation.x = 0.060301
        t_cam.transform.translation.y = -0.06
        t_cam.transform.translation.z = -0.107
        t_cam.transform.rotation.w = 1.0 # Identity rotation relative to EE

        # Publish static transform for lbr_link_0 -> map_alt (Stationary World)
        t_world = TransformStamped()
        t_world.header.stamp = self.get_clock().now().to_msg()
        t_world.header.frame_id = 'lbr_link_0'
        t_world.child_frame_id = 'map_alt' 
        t_world.transform.translation.x = 0.0
        t_world.transform.translation.y = 0.0
        t_world.transform.translation.z = 0.0
        t_world.transform.rotation.w = 1.0

        # Publish static transform for lbr_link_0 -> viz_link_0 (Visual Sync)
        t_viz = TransformStamped()
        t_viz.header.stamp = self.get_clock().now().to_msg()
        t_viz.header.frame_id = 'lbr_link_0'
        t_viz.child_frame_id = 'viz_link_0'
        t_viz.transform.rotation.w = 1.0
        
        self.pose_file_path = os.path.expanduser('~/.ros/wpg_last_pose.json')
        self.load_last_pose()
        
        self.static_broadcaster.sendTransform([t_cam, t_world, t_viz])


    def width_callback(self, msg):
        self.gripper_width = msg.data

    def save_last_pose(self):
        """Save the last known visualization pose to a file."""
        try:
            data = {
                'position': [float(x) for x in self.current_vis_position],
                'rpy': [float(x) for x in self.current_vis_rpy],
                'q': [float(x) for x in self.current_vis_q]
            }
            with open(self.pose_file_path, 'w') as f:
                json.dump(data, f)
            self.get_logger().info(f"Saved last pose to {self.pose_file_path}. Pos={data['position']}, Q={data['q']}")
        except Exception as e:
            self.get_logger().warn(f"Failed to save last pose: {e}")

    def load_last_pose(self):
        """Load the last known visualization pose from a file."""
        try:
            if os.path.exists(self.pose_file_path):
                with open(self.pose_file_path, 'r') as f:
                    data = json.load(f)
                self.current_vis_position = data.get('position', [0.0, 0.0, 0.0])
                self.current_vis_rpy = data.get('rpy', [0.0, 0.0, 0.0])
                self.current_vis_q = data.get('q', [0.0] * 7)
                self.get_logger().info(f"Loaded last pose from {self.pose_file_path}. Pos={self.current_vis_position}, Q={self.current_vis_q}")
            else:
                self.get_logger().info("No last pose file found. Using defaults.")
                self.current_vis_position = [0.0, 0.0, 0.0]
                self.current_vis_rpy = [0.0, 0.0, 0.0]
        except Exception as e:
            self.get_logger().warn(f"Failed to load last pose: {e}")
            self.current_vis_position = [0.0, 0.0, 0.0]
            self.current_vis_rpy = [0.0, 0.0, 0.0]

    def gripped_callback(self, msg):
        self.is_gripped = msg.data

    def update_visualization_state(self, q=None, v=None, effort=None, ext_torque=None):
        # Optimized: Just stash the latest raw data. No math here.
        with self.state_lock:
            if q is not None: self.current_vis_q = list(q)
            if v is not None: self.current_vis_v = list(v)
            if effort is not None: self.current_vis_effort = list(effort)
            if ext_torque is not None: self.current_vis_ext_torque = list(ext_torque)
        
        self.last_fri_update_time = self.get_clock().now()

    def _visualization_timer_callback(self):
        # Heavy data processing moved to this 20Hz background thread
            
        now = self.get_clock().now()
        stamp = now.to_msg()
        
        # 0. Capture snapshot
        with self.state_lock:
            q_curr = list(self.current_vis_q)
            v_curr = list(self.current_vis_v)
            effort_curr = list(self.current_vis_effort)
            ext_torque_curr = list(self.current_vis_ext_torque)

        # 1. Perform Math in background with lock
        try:
            with self.casadi_lock:
                p_vis = np.array(self.client.fk_func(q_curr)).flatten()
                rpy_vis = np.array(self.client.fk_rpy_func(q_curr)).flatten()
                wrench_ext = np.array(self.client.wrench_func(q_curr, ext_torque_curr)).flatten()
                
                # Update link positions for markers
                self.current_vis_links = {}
                for i in range(8):
                    link_name = f"lbr_link_{i}"
                    p, quat = self.client.get_link_pose(link_name, q_curr)
                    self.current_vis_links[link_name] = {'p': p, 'quat': quat}
            
            # Stash results
            self.current_vis_position = list(p_vis)
            self.current_vis_rpy = list(rpy_vis)
            self.current_vis_wrench = list(wrench_ext)
            
        except Exception as e:
            # Data might be incomplete during startup
            return

        # Gather all transforms for atomic update
        transforms = []

        # 1. End-effector TF (Inverted to fix orientation as per prior work)
        t_ee = TransformStamped()
        t_ee.header.stamp = stamp
        t_ee.header.frame_id = 'lbr_link_ee' 
        t_ee.child_frame_id = 'lbr_link_0' 
        
        r_curr = R.from_euler('xyz', self.current_vis_rpy)
        p_curr = np.array(self.current_vis_position)
        r_inv = r_curr.inv()
        p_inv = -r_inv.apply(p_curr)
        quat_inv = r_inv.as_quat()
        
        t_ee.transform.translation.x = p_inv[0]
        t_ee.transform.translation.y = p_inv[1]
        t_ee.transform.translation.z = p_inv[2]
        t_ee.transform.rotation.x = quat_inv[0]
        t_ee.transform.rotation.y = quat_inv[1]
        t_ee.transform.rotation.z = quat_inv[2]
        t_ee.transform.rotation.w = quat_inv[3]
        transforms.append(t_ee)
        
        # 2. Clamp TFs
        for side in ['l', 'r']:
            t_clamp = TransformStamped()
            t_clamp.header.stamp = stamp
            t_clamp.header.frame_id = 'lbr_link_ee'
            t_clamp.child_frame_id = f'clamp_{side}'
            
            # X-axis is the gripping axis as per user correction
            offset_x = (self.gripper_width / 2.0) / 1000.0
            if side == 'l':
                offset_x = -offset_x
            
            t_clamp.transform.translation.x = offset_x
            t_clamp.transform.translation.y = 0.0
            t_clamp.transform.translation.z = 0.150
            t_clamp.transform.rotation.w = 1.0
            transforms.append(t_clamp)

        # Atomic TF Update
        self.tf_broadcaster.sendTransform(transforms)

        # 3. Joint States for RobotModel
        js = JointState()
        js.header.stamp = stamp
        js.name = [f'viz_joint_a{i+1}' for i in range(7)]
        js.position = [float(x) for x in self.current_vis_q]
        js.velocity = [float(x) for x in self.current_vis_v]
        js.effort = [float(x) for x in self.current_vis_effort]
        self.joint_state_pub.publish(js)

        # 4. External Torques
        et_msg = Float64MultiArray()
        et_msg.data = [float(x) for x in self.current_vis_ext_torque]
        self.external_torque_pub.publish(et_msg)

        # 5. EE Wrench
        # Note: current_vis_wrench is in lbr_link_0 axes.
        # To show it at the EE in RViz, we use lbr_link_ee frame and rotate the vector.
        force_glob = np.array(self.current_vis_wrench[:3])
        torque_glob = np.array(self.current_vis_wrench[3:]) * 0
        
        # r_curr is the Rotation from Base to EE (global to local is inv)
        r_curr = R.from_euler('xyz', self.current_vis_rpy)
        force_loc = r_curr.inv().apply(force_glob)
        torque_loc = r_curr.inv().apply(torque_glob)

        wrench_msg = WrenchStamped()
        wrench_msg.header.stamp = stamp
        wrench_msg.header.frame_id = 'lbr_link_ee'
        wrench_msg.wrench.force.x = float(force_loc[0])
        wrench_msg.wrench.force.y = float(force_loc[1])
        wrench_msg.wrench.force.z = float(force_loc[2])
        wrench_msg.wrench.torque.x = float(torque_loc[0])
        wrench_msg.wrench.torque.y = float(torque_loc[1])
        wrench_msg.wrench.torque.z = float(torque_loc[2])
        self.ee_wrench_pub.publish(wrench_msg)

        wrench_msg = WrenchStamped()
        wrench_msg.header.stamp = stamp
        wrench_msg.header.frame_id = 'lbr_link_0'
        
        # Use stashed wrench values calculated in this thread
        force_glob = np.array(self.current_vis_wrench[:3])
        torque_glob = np.array(self.current_vis_wrench[3:])
        
        wrench_msg.wrench.force.x = float(force_glob[0])
        wrench_msg.wrench.force.y = float(force_glob[1])
        wrench_msg.wrench.force.z = float(force_glob[2])
        wrench_msg.wrench.torque.x = float(torque_glob[0])
        wrench_msg.wrench.torque.y = float(torque_glob[1])
        wrench_msg.wrench.torque.z = float(torque_glob[2])
        self.ee_original_wrench_pub.publish(wrench_msg)

        # 6. Torque Visual Markers
        torque_markers = MarkerArray()
        # Scale for arrows: 0.1m per 10Nm
        TORQUE_SCALE = 0.01 
        
        # We'll show external torques as BLUE arrows and measured torques as GREEN arrows
        for i in range(7):
            link_name = f"viz_link_{i+1}" # A1 is on link 1, etc.
            
            # External Torque Marker (Blue)
            m_ext = Marker()
            m_ext.header.stamp = stamp
            m_ext.header.frame_id = link_name
            m_ext.ns = "external_torques"
            m_ext.id = i
            m_ext.type = Marker.ARROW
            m_ext.action = Marker.ADD
            
            val = self.current_vis_ext_torque[i]
            
            # Use local frame origin
            m_ext.pose.position.x = 0.0
            m_ext.pose.position.y = 0.0
            m_ext.pose.position.z = 0.0
            
            # Scale and Direction
            m_ext.scale.x = 0.02 # Shaft diameter
            m_ext.scale.y = 0.04 # Head diameter
            m_ext.scale.z = abs(val) * TORQUE_SCALE + 0.005 # Ensure some visibility
            
            # Point along Z-axis (standard joint axis in KUKA links)
            m_ext.color.a = 0.8
            m_ext.color.b = 1.0 # Blue
            if val < 0:
                # Flip arrow if negative torque
                m_ext.pose.orientation.x = 1.0 
                m_ext.pose.orientation.w = 0.0
            else:
                m_ext.pose.orientation.w = 1.0
            
            torque_markers.markers.append(m_ext)

        self.torque_marker_publisher.publish(torque_markers)

        
        # Publish EE Pose for feedback
        # This must be EE in Base frame for state machine to compare with target
        ee_pose = Pose()
        ee_pose.position.x = p_curr[0]
        ee_pose.position.y = p_curr[1]
        ee_pose.position.z = p_curr[2]
        quat_curr = r_curr.as_quat()
        ee_pose.orientation.x = quat_curr[0]
        ee_pose.orientation.y = quat_curr[1]
        ee_pose.orientation.z = quat_curr[2]
        ee_pose.orientation.w = quat_curr[3]
        self.ee_pose_pub.publish(ee_pose)
        
        # Publish Target Feedback if available
        if self.target_pose:
            self.target_feedback_pub.publish(self.target_pose)
        
        # Publish markers
        marker_array = MarkerArray()
        lifetime = Duration(seconds=0.5).to_msg()

        # 1. Ball for End Effector
        marker_ee = Marker()
        marker_ee.header.stamp = stamp
        marker_ee.header.frame_id = 'lbr_link_ee'
        marker_ee.ns = "end_effector"
        marker_ee.id = 0
        marker_ee.type = Marker.SPHERE
        marker_ee.action = Marker.ADD
        marker_ee.pose.orientation.w = 1.0
        marker_ee.scale.x = 0.05
        marker_ee.scale.y = 0.05
        marker_ee.scale.z = 0.05
        marker_ee.color.a = 1.0
        marker_ee.color.r = 1.0 # Red
        marker_ee.color.g = 0.0
        marker_ee.color.b = 0.0
        marker_ee.lifetime = lifetime
        marker_ee.frame_locked = True
        marker_array.markers.append(marker_ee)
        
        # 2. Box for Camera
        marker_cam = Marker()
        marker_cam.header.stamp = stamp
        marker_cam.header.frame_id = 'zed_camera_center'
        marker_cam.ns = "camera_box"
        marker_cam.id = 1
        marker_cam.type = Marker.CUBE
        marker_cam.action = Marker.ADD
        marker_cam.pose.orientation.w = 1.0
        marker_cam.scale.x = 0.05 # 5cm box
        marker_cam.scale.y = 0.2
        marker_cam.scale.z = 0.05
        marker_cam.color.a = 1.0
        marker_cam.color.r = 0.0
        marker_cam.color.g = 0.0 # Green
        marker_cam.color.b = 0.0
        marker_cam.lifetime = lifetime
        marker_cam.frame_locked = True
        marker_array.markers.append(marker_cam)
        
        # 3. Clamp Markers
        for i, side in enumerate(['l', 'r']):
            marker_clamp = Marker()
            marker_clamp.header.stamp = stamp
            marker_clamp.header.frame_id = f'clamp_{side}'
            marker_clamp.ns = "clamps"
            marker_clamp.id = 10 + i
            marker_clamp.type = Marker.CUBE
            marker_clamp.action = Marker.ADD
            marker_clamp.pose.orientation.w = 1.0
            marker_clamp.scale.x = 0.025
            marker_clamp.scale.y = 0.025
            marker_clamp.scale.z = 0.085
            marker_clamp.color.a = 0.8
            marker_clamp.color.r = 0.75 # Silver/Grey
            marker_clamp.color.g = 0.75
            marker_clamp.color.b = 0.75
            marker_clamp.lifetime = lifetime
            marker_clamp.frame_locked = True
            marker_array.markers.append(marker_clamp)
        
        # 4. Gripper Body
        # Dimensions: 48, 120, 80 mm -> 0.048, 0.12, 0.08 m
        # COM: (0, 0, -0.05) m from lbr_link_ee
        marker_gripper = Marker()
        marker_gripper.header.stamp = stamp
        marker_gripper.header.frame_id = 'lbr_link_ee'
        marker_gripper.ns = "gripper_body"
        marker_gripper.id = 20
        marker_gripper.type = Marker.CUBE
        marker_gripper.action = Marker.ADD
        marker_gripper.pose.position.z = 0.075
        marker_gripper.pose.orientation.w = 1.0
        marker_gripper.scale.x = 0.12
        marker_gripper.scale.y = 0.048
        marker_gripper.scale.z = 0.08
        marker_gripper.color.a = 0.6
        marker_gripper.color.r = 0.4
        marker_gripper.color.g = 0.4
        marker_gripper.color.b = 0.4
        marker_gripper.lifetime = lifetime
        marker_gripper.frame_locked = True
        marker_array.markers.append(marker_gripper)

        # 5. Gripped Object
        # Dimensions: 10, 10, 10 mm -> 0.01 m cube
        # COM: (0, 0, -0.20) m from lbr_link_ee
        # Only visible if is_gripped is True
        marker_object = Marker()
        marker_object.header.stamp = stamp
        marker_object.header.frame_id = 'lbr_link_ee'
        marker_object.ns = "gripped_object"
        marker_object.id = 30
        marker_object.type = Marker.CUBE
        marker_object.action = Marker.ADD if self.is_gripped else Marker.DELETE
        marker_object.pose.position.z = 0.20
        marker_object.pose.orientation.w = 1.0
        marker_object.scale.x = 0.01
        marker_object.scale.y = 0.01
        marker_object.scale.z = 0.01
        marker_object.color.a = 1.0
        marker_object.color.r = 1.0 # Bright Red
        marker_object.color.g = 1.0 # Yellow
        marker_object.color.b = 0.0
        marker_object.lifetime = lifetime
        marker_object.frame_locked = True
        marker_array.markers.append(marker_object)
        
        self.marker_publisher.publish(marker_array)

    def target_pose_callback(self, msg):
        self.target_pose = msg
        self.get_logger().info(f'Received target pose: x={msg.position.x:.3f}, y={msg.position.y:.3f}, z={msg.position.z:.3f}')
        
    def clicked_point_callback(self, msg):
        if self.block_manual_control:
            # Silence this warning to avoid user confusion. 
            # Click handling is migrated to manual_sm_node or automated state_machine.
            return
        try:
            # Transform point to robot base frame (lbr_link_0)
            transform = self.tf_buffer.lookup_transform('lbr_link_0', msg.header.frame_id, rclpy.time.Time())
            p_transformed = tf2_geometry_msgs.do_transform_point(msg, transform)
            
            target_x = p_transformed.point.x
            target_y = p_transformed.point.y
            target_z = p_transformed.point.z

            gripper_height = 0.214
            # adjust height such that we get 30mm of contact with the object
            target_z = max(target_z + gripper_height - 0.060, gripper_height)
            
            self.get_logger().info(f"Clicked point received! Moving to: x={target_x:.3f}, y={target_y:.3f}, z={target_z:.3f}")
            
            # Construct new target pose
            # Use current orientation (keep it simple for now)
            # Create Quaternion from current RPY
            r = R.from_euler('xyz', self.current_vis_rpy)
            quat = r.as_quat()
            
            new_target = Pose()
            new_target.position.x = target_x
            new_target.position.y = target_y
            new_target.position.z = target_z
            new_target.orientation.x = quat[0]
            new_target.orientation.y = quat[1]
            new_target.orientation.z = quat[2]
            new_target.orientation.w = quat[3]
            
            # Update target pose
            self.target_pose = new_target
            
        except Exception as e:
            self.get_logger().error(f"Failed to transform clicked point: {e}")
        
    def run_fri_loop(self):
        """Run FRI loop in separate thread"""
        self.get_logger().info('FRI loop thread started')
        try:
            while self.fri_running and self.success:
                self.success = self.app.step()
                
                # Check if session ended
                if self.client.robotState().getSessionState() == fri.ESessionState.IDLE:
                    self.get_logger().info('FRI session ended (IDLE state)')
                    break
        except Exception as e:
            self.get_logger().error(f'FRI loop error: {e}')
            self.get_logger().error(f'Traceback:\n{traceback.format_exc()}')
        finally:
            self.get_logger().info('FRI loop thread ending')

class FRIClient(fri.LBRClient):
    def __init__(self, ik, node, controller_type='p_controller', Kp=2.0, Kp_angular=0.5, 
                 stiffness=100.0, damping=10.0, stiffness_angular=20.0, damping_angular=2.0):
        super().__init__()
        self.ik = ik
        self.node = node
        self.q = None
        self.q_last = None
        self.v = np.zeros(7)
        self.effort = np.zeros(7)
        self.ext_torque = np.zeros(7)
        
        # Initialize Controller
        self.node.get_logger().info(f"Creating controller: {controller_type} with Kp={Kp}, Kp_angular={Kp_angular}")
        try:
            self.controller = create_controller(controller_type, Kp=Kp, Kp_angular=Kp_angular,
                                              stiffness=stiffness, damping=damping,
                                              stiffness_angular=stiffness_angular, damping_angular=damping_angular)
        except Exception as e:
            self.node.get_logger().error(f"Failed to create controller: {e}")
            raise e
        
        # Setup FK functions using CasADi
        import casadi as ca
        q_sym = ca.SX.sym('q', self.ik.robot.ndof)
        p_sym = self.ik.robot.get_global_link_position("lbr_link_ee", q_sym)
        self.fk_func = ca.Function('fk', [q_sym], [p_sym])
        
        # Setup FK function for orientation (RPY)
        rpy_sym = self.ik.robot.get_global_link_rpy("lbr_link_ee", q_sym)
        self.fk_rpy_func = ca.Function('fk_rpy', [q_sym], [rpy_sym])
        
        # Link pose functions
        self.link_pose_funcs = {}
        for i in range(8):
            name = f"lbr_link_{i}"
            p = self.ik.robot.get_global_link_position(name, q_sym)
            q = self.ik.robot.get_global_link_quaternion(name, q_sym)
            self.link_pose_funcs[name] = ca.Function(f'fk_{name}', [q_sym], [p, q])

        # Setup Wrench Estimation function (W = pseudo-inverse(J^T) * tau)
        import casadi as ca
        J_sym = self.ik.robot.get_global_link_geometric_jacobian("lbr_link_ee", q_sym)
        tau_sym = ca.SX.sym('tau', 7)
        # Wrench W: [Fx, Fy, Fz, Tx, Ty, Tz]
        # tau = J^T * W  => W = pinv(J^T) * tau
        # In optas/casadi, pinv is often numerically unstable near singularities.
        # We'll use a small regularization term.
        JT = J_sym.T
        wrench_expr = ca.solve(JT.T @ JT + 1e-6 * ca.SX.eye(6), JT.T @ tau_sym)
        self.wrench_func = ca.Function('wrench', [q_sym, tau_sym], [wrench_expr])

        # Initialization flag to track if initial pose has been set
        self.initialized = False
        self.initial_p_z = None
        self.initial_x = None
        self.initial_y = None
        self.initial_roll = None
        self.initial_pitch = None
        self.initial_yaw = None
        
        # Track computed absolute target from relative poses
        self.computed_target_x = None
        self.computed_target_y = None
        self.computed_target_z = None
        self.last_relative_pose_id = None  # Track when new relative pose arrives

    def get_link_pose(self, name, q_val):
        if name in self.link_pose_funcs:
            res = self.link_pose_funcs[name](q_val)
            return np.array(res[0]).flatten(), np.array(res[1]).flatten()
        return None, None

    def update_vis(self, q_val, v_val=None, effort_val=None, ext_torque_val=None):
        """Helper to update visualization state from joint configuration"""
        # Minimum work: just send the raw numbers. Math happens in ROS thread.
        self.node.update_visualization_state(
            q=q_val,
            v=v_val if v_val is not None else self.v,
            effort=effort_val if effort_val is not None else self.effort,
            ext_torque=ext_torque_val if ext_torque_val is not None else self.ext_torque
        )

    def monitor(self):
        # Update visualization during monitoring (keep TF alive)
        # Use measured position since we are just observing
        q_meas = self.robotState().getMeasuredJointPosition()
        
        # Update states
        dt = self.robotState().getSampleTime()
        if self.q_last is not None and dt > 0:
            self.v = (q_meas - self.q_last) / dt
        self.q_last = q_meas.copy()
        
        # Update states
        raw_effort = self.robotState().getMeasuredTorque()
        raw_ext_torque = self.robotState().getExternalTorque()
        
        self.effort = np.array(raw_effort).copy()
        self.ext_torque = np.array(raw_ext_torque).copy()
        
        self.update_vis(q_meas)

    def onStateChange(self, old_state, new_state):
        self.node.get_logger().info(f"FRI State changed from {old_state} to {new_state}")
        
        # Publish new state
        msg = Int8()
        msg.data = int(new_state)
        self.node.fri_state_pub.publish(msg)
        
        if new_state == fri.ESessionState.MONITORING_READY:
            self.q = None
            self.initialized = False  # Reset initialization flag
            self.node.target_pose = None # Reset target pose
            self.node.get_logger().info("Target pose reset due to connection state change to MONITORING_READY")

    def waitForCommand(self):
        self.q = self.robotState().getIpoJointPosition()
        self.robotCommand().setJointPosition(self.q.astype(np.float32))
        
        # Update states
        q_meas = self.robotState().getMeasuredJointPosition()
        dt = self.robotState().getSampleTime()
        if self.q_last is not None and dt > 0:
            self.v = (q_meas - self.q_last) / dt
        self.q_last = q_meas.copy()
        
        raw_effort = self.robotState().getMeasuredTorque()
        raw_ext_torque = self.robotState().getExternalTorque()
        self.effort = np.array(raw_effort).copy()
        self.ext_torque = np.array(raw_ext_torque).copy()
        
        # Update visualization during wait (keep TF alive)
        self.update_vis(self.q)
        
        # Initialize all initial values with Loc
        if not hasattr(self, 'initialized') or not self.initialized:
             with self.node.casadi_lock:
                 p_curr = self.fk_func(self.q)
                 rpy_curr = self.fk_rpy_func(self.q)
             
             self.initial_x = float(p_curr[0])
             self.initial_y = float(p_curr[1])
             self.initial_p_z = float(p_curr[2])
             self.initial_roll = float(rpy_curr[0])
             self.initial_pitch = float(rpy_curr[1])
             self.initial_yaw = float(rpy_curr[2])
             
             self.initial_rotation = R.from_euler('xyz', [self.initial_roll, self.initial_pitch, self.initial_yaw])
             self.initial_pose = np.array(p_curr).flatten() 
             self.initialized = True
             self.node.get_logger().info(f"Initial pose set: x={self.initial_x:.4f}, y={self.initial_y:.4f}, z={self.initial_p_z:.4f}")

    def command(self):
        try:
            if self.q is None:
                 self.q = self.robotState().getIpoJointPosition()
            
            # Cartesian safety limits (in meters)
            cartesian_limits = {
                "x_min": -1.0, "x_max": 1.0,
                "y_min": -1.0, "y_max": 1.0,
                "z_min": 0.215, "z_max": 0.800
            }
            
            # Get current pose with lock
            with self.node.casadi_lock:
                p_curr = self.fk_func(self.q)
                rpy_curr = self.fk_rpy_func(self.q)
            
            current_x, current_y, current_z = float(p_curr[0]), float(p_curr[1]), float(p_curr[2])
            current_a, current_b, current_c = float(rpy_curr[0]), float(rpy_curr[1]), float(rpy_curr[2])
            
            # Target check
            if self.node.target_pose is None:
                self.robotCommand().setJointPosition(self.q.astype(np.float32))
                return
            
            target_x_raw = self.node.target_pose.position.x
            target_y_raw = self.node.target_pose.position.y
            target_z_raw = self.node.target_pose.position.z
            
            # NaN Sentinel: HALT IMMEDIATELY
            if math.isnan(target_x_raw) or math.isnan(target_y_raw) or math.isnan(target_z_raw):
                # Just hold current configuration
                self.robotCommand().setJointPosition(self.q.astype(np.float32))
                return
            
            # Absolute mode logic
            target_x, target_y = target_x_raw, target_y_raw
            target_z = target_z_raw if target_z_raw != 0.0 else current_z
            
            # Construct State Dictionaries for Controller
            current_pose = {
                'position': np.array([current_x, current_y, current_z]),
                'orientation': R.from_euler('xyz', [current_a, current_b, current_c])
            }
            
            target_pose = {
                'position': np.array([target_x, target_y, target_z]),
                'orientation': self.initial_rotation # Maintaining legacy behavior of tracking initial orientation
            }
            
            # Compute Wrench for Controller (needed for Impedance)
            # Use lock to access CasADi function thread-safely if needed (though we're in command loop)
            # Actually, calculate it here:
            raw_ext_torque = self.robotState().getExternalTorque()
            ext_torque_np = np.array(raw_ext_torque)
            
            # W = pinv(J.T) * tau_ext
            # Note: wrench_func implementation in __init__ was: wrench = solve(JT*J + eps, JT * tau)
            # This returns wrench in BASE frame
            with self.node.casadi_lock:
                 wrench_res = self.wrench_func(self.q, ext_torque_np)
            
            wrench = np.array(wrench_res).flatten() # [Fx, Fy, Fz, Tx, Ty, Tz]
            
            # Compute Command via Controller
            dt = self.robotState().getSampleTime()
            vg = self.controller.compute_command(current_pose, target_pose, self.q, dt, wrench=wrench)

            # Update values for vis thread
            q_meas = self.robotState().getMeasuredJointPosition()
            dt_fri = self.robotState().getSampleTime()
            if self.q_last is not None and dt_fri > 0:
                self.v = (q_meas - self.q_last) / dt_fri
            self.q_last = q_meas.copy()
            self.effort = np.array(self.robotState().getMeasuredTorque()).copy()
            self.ext_torque = np.array(self.robotState().getExternalTorque()).copy()

            # Solve IK with Lock
            dt = self.robotState().getSampleTime()
            with self.node.casadi_lock:
                self.q = self.ik(self.q, vg, dt)
            
            self.robotCommand().setJointPosition(self.q.astype(np.float32))
            
            # Send latest state to background thread
            self.update_vis(self.q, self.v, self.effort, self.ext_torque)
            
        except Exception as e:
            self.node.get_logger().error(f'Error in command(): {e}')
            self.node.get_logger().error(f'Traceback:\n{traceback.format_exc()}')
            # Hold current position on error
            if self.q is not None:
                self.robotCommand().setJointPosition(self.q.astype(np.float32))




def main(args=None):
    rclpy.init(args=args)
    node = FRINode()
    
    
    if not node.success:
        node.get_logger().warn('FRI connection failed! Running in VISUALIZATION ONLY mode using last known pose.')
        # Do NOT exit, do NOT start FRI thread
        node.fri_running = False
    else:
        node.get_logger().info('FRI connection established. Starting FRI loop in background thread.')
        # Start FRI loop in daemon thread
        node.fri_running = True
        fri_thread = threading.Thread(target=node.run_fri_loop, daemon=True)
        fri_thread.start()
    
    try:
        # Run ROS2 in main thread
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt received')
    finally:
        # Save pose on exit
        node.save_last_pose()

        # Signal FRI loop to stop
        node.fri_running = False
        
        # Wait for thread to finish (allow last step to complete)
        if 'fri_thread' in locals() and fri_thread.is_alive():
            fri_thread.join(timeout=2.0)
            
        # Now disconnect
        try:
            node.app.disconnect()
        except Exception as e:
            pass # Ignore disconnect errors (likely already disconnected or never connected)
        
        
        node.destroy_node()
        rclpy.shutdown()
        node.get_logger().info('Goodbye')
        return 0

if __name__ == '__main__':
    sys.exit(main() or 0)

