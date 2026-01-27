import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from std_msgs.msg import String, Int8, Float32, Bool
from sensor_msgs.msg import PointCloud2, JointState
from geometry_msgs.msg import Pose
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
        
        self.declare_parameter('manhattan', True)
        self.manhattan_enabled = self.get_parameter('manhattan').get_parameter_value().bool_value
        self.get_logger().info(f"Manhattan path enabled: {self.manhattan_enabled}")
        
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

        # Manhattan path mode subscriber
        self.path_mode = 0 # 0=Default, 1=Pick (XY->Rot->Z), 2=Drop (Z->Rot->XY)
        self.path_mode_sub = self.create_subscription(
            Int8,
            '/wpg/path_mode',
            self.path_mode_callback,
            10)

        # Publishers for feedback control:
        self.ee_pose_pub = self.create_publisher(Pose, '/wpg/ee_pose', 10)
        self.target_feedback_pub = self.create_publisher(Pose, '/wpg/target_feedback', 10)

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
        self.client = FRIClient(self.ik, self)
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
        
        self.current_vis_position = [0.0, 0.0, 0.0]
        self.current_vis_rpy = [0.0, 0.0, 0.0]
        self.current_vis_q = [0.0] * 7
        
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

    def path_mode_callback(self, msg):
        self.path_mode = msg.data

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

    def update_visualization_state(self, position, rpy, q=None):
        # This method is called from the FRI command loop (different thread)
        # For simple float assignments, Python's GIL often makes it "safe enough" for visualization.
        self.current_vis_position = position
        self.current_vis_rpy = rpy
        if q is not None:
            self.current_vis_q = list(q)
        self.last_fri_update_time = self.get_clock().now()

    def _visualization_timer_callback(self):
        # We always publish the last known state to keep the TF tree alive in RViz
        # even if FRI updates are temporarily paused or the robot is stationary.
            
        now = self.get_clock().now()
        stamp = now.to_msg()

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
        self.joint_state_pub.publish(js)

        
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
        marker_cam.header.frame_id = 'zed_left_camera_frame_optical'
        marker_cam.ns = "camera_box"
        marker_cam.id = 1
        marker_cam.type = Marker.CUBE
        marker_cam.action = Marker.ADD
        marker_cam.pose.orientation.w = 1.0
        marker_cam.scale.x = 0.05 # 5cm box
        marker_cam.scale.y = 0.05
        marker_cam.scale.z = 0.05
        marker_cam.color.a = 1.0
        marker_cam.color.r = 0.0
        marker_cam.color.g = 1.0 # Green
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
        marker_gripper.pose.position.z = 0.05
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
    def __init__(self, ik, node):
        super().__init__()
        self.ik = ik
        self.node = node
        self.q = None
        
        # P-Controller gain
        self.Kp = 2.0 
        self.Kp_angular = 0.5
        
        # Setup FK functions using CasADi
        import casadi as ca
        q_sym = ca.SX.sym('q', self.ik.robot.ndof)
        p_sym = self.ik.robot.get_global_link_position("lbr_link_ee", q_sym)
        self.fk_func = ca.Function('fk', [q_sym], [p_sym])
        
        # Setup FK function for orientation (RPY)
        rpy_sym = self.ik.robot.get_global_link_rpy("lbr_link_ee", q_sym)
        self.fk_rpy_func = ca.Function('fk_rpy', [q_sym], [rpy_sym])
        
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

    def update_vis(self, q_val):
        """Helper to update visualization state from joint configuration"""
        try:
            p_vis = self.fk_func(q_val)
            rpy_vis = self.fk_rpy_func(q_val)
            self.node.update_visualization_state(
                [float(p_vis[0]), float(p_vis[1]), float(p_vis[2])],
                [float(rpy_vis[0]), float(rpy_vis[1]), float(rpy_vis[2])],
                q_val
            )
        except Exception as e:
            self.node.get_logger().error(f"Error updating visualization: {e}")

    def monitor(self):
        # Update visualization during monitoring (keep TF alive)
        # Use measured position since we are just observing
        q_meas = self.robotState().getMeasuredJointPosition()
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
        
        # Update visualization during wait (keep TF alive)
        self.update_vis(self.q)
        
        # Initialize all initial values (not just Z)
        if not hasattr(self, 'initialized') or not self.initialized:
             p_curr = self.fk_func(self.q)
             rpy_curr = self.fk_rpy_func(self.q)
             self.initial_x = float(p_curr[0])
             self.initial_y = float(p_curr[1])
             self.initial_p_z = float(p_curr[2])
             self.initial_roll = float(rpy_curr[0])
             self.initial_pitch = float(rpy_curr[1])
             self.initial_yaw = float(rpy_curr[2])
             
             # Store initial rotation as Rotation object
             # Assuming 'xyz' convention for RPY from optas
             self.initial_rotation = R.from_euler('xyz', [self.initial_roll, self.initial_pitch, self.initial_yaw])
             
             self.initial_pose = np.array(p_curr).flatten()  # Convert CasADi DM to numpy
             self.initialized = True
             self.node.get_logger().info(f"Initial pose set: x={self.initial_x:.4f}, y={self.initial_y:.4f}, z={self.initial_p_z:.4f}, roll={self.initial_roll:.4f}, pitch={self.initial_pitch:.4f}, yaw={self.initial_yaw:.4f}")

    def command(self):
        try:
            if self.q is None:
                 self.q = self.robotState().getIpoJointPosition()
            
            
            # Cartesian safety limits (in meters)
            cartesian_limits = {
                "x_min": -1000.0,
                "x_max": 1000.0,
                "y_min": -1000.0,
                "y_max": 1000.0,
                "z_min": 0.215,  # 100mm minimum height
                "z_max": 0.800   # 800mm maximum height
            }
            
            # Get current end-effector pose (position)
            p_curr = self.fk_func(self.q)
            current_x = float(p_curr[0])
            current_y = float(p_curr[1])
            current_z = float(p_curr[2])
            
            # Get current end-effector orientation (RPY angles)
            rpy_curr = self.fk_rpy_func(self.q)
            current_a = float(rpy_curr[0])  # Roll
            current_b = float(rpy_curr[1])  # Pitch
            current_c = float(rpy_curr[2])  # Yaw
            
            # Check if already initialized (should be done in waitForCommand)
            if not hasattr(self, 'initialized') or not self.initialized:
                # Fallback initialization if somehow skipped
                self.initial_x = current_x
                self.initial_y = current_y
                self.initial_p_z = current_z
                self.initial_pose = np.array(p_curr).flatten()  # Convert CasADi DM to numpy
                self.initialized = True
                self.node.get_logger().warn(f"Late initialization in command(): x={self.initial_x:.4f}, y={self.initial_y:.4f}, z={self.initial_p_z:.4f}")
                # Skip control on first iteration - just hold current position
                self.robotCommand().setJointPosition(self.q.astype(np.float32))
                return
            
            
            # Get target pose from subscription
            # If no target pose received yet, hold current position
            if self.node.target_pose is None:
                self.robotCommand().setJointPosition(self.q.astype(np.float32))
                return
            
            # Extract target position from Pose message
            # Check for NaN sentinel values (means "stay at current position")
            target_x_raw = self.node.target_pose.position.x
            target_y_raw = self.node.target_pose.position.y
            target_z_raw = self.node.target_pose.position.z
            
            # If any position is NaN, stay at current position
            if math.isnan(target_x_raw) or math.isnan(target_y_raw) or math.isnan(target_z_raw):
                self.node.get_logger().debug('Received sentinel pose (NaN) - staying at current position')
                self.robotCommand().setJointPosition(self.q.astype(np.float32))
                return
            
            # Check for relative offset mode (orientation.w = -1.0)
            # In this mode, the position values are deltas to add to current position
            is_relative_mode = (self.node.target_pose.orientation.w == -1.0)
            
            if is_relative_mode:
                # Create a unique ID for this pose (using the delta values as fingerprint)
                current_pose_id = (target_x_raw, target_y_raw, target_z_raw)
                
                # Check if this is a NEW relative pose (different from last one)
                if current_pose_id != self.last_relative_pose_id:
                    # New plane detected! Compute absolute target from current position + delta
                    self.computed_target_x = current_x + target_x_raw
                    self.computed_target_y = current_y + target_y_raw
                    # Z=0 means maintain current Z even in relative mode
                    self.computed_target_z = current_z + target_z_raw if target_z_raw != 0.0 else current_z
                    self.last_relative_pose_id = current_pose_id
                    self.node.get_logger().info(f'New plane detected! Computed absolute target: x={self.computed_target_x:.3f}, y={self.computed_target_y:.3f}, z={self.computed_target_z:.3f}')
                
                # Use the cached computed target (doesn't change as robot moves)
                target_x = self.computed_target_x
                target_y = self.computed_target_y
                target_z = self.computed_target_z
            else:
                # Absolute mode: use position directly
                target_x = target_x_raw
                target_y = target_y_raw
                # Z=0 is treated as sentinel value meaning "maintain current Z"
                target_z = target_z_raw if target_z_raw != 0.0 else current_z
            
            # Store original targets before clamping for limit violation check
            original_x, original_y, original_z = target_x, target_y, target_z
            
            # Apply Cartesian limits
            target_x = max(min(target_x, cartesian_limits["x_max"]), cartesian_limits["x_min"])
            target_y = max(min(target_y, cartesian_limits["y_max"]), cartesian_limits["y_min"])
            target_z = max(min(target_z, cartesian_limits["z_max"]), cartesian_limits["z_min"])
            
            # Check if limits were violated (compare clamped vs original)
            if (target_x != original_x or target_y != original_y or target_z != original_z):
                self.node.get_logger().warn(f"Target pose clamped to safety limits!")
            
            # Calculate position errors
            error_x = target_x - current_x
            error_y = target_y - current_y
            error_z = target_z - current_z
            
            # Check if position is reached (within 2mm tolerance)
            position_tolerance = 0.002  # 2mm
            position_error = np.sqrt(error_x**2 + error_y**2 + error_z**2)
            
            # Position reached check (could be used for future feedback)
            if position_error < position_tolerance:
                self.node.get_logger().debug(f"Position reached: error={position_error*1000:.2f}mm")
            
            # Velocity Goal (P-Controller for position)
            v_x = self.Kp * error_x
            v_y = self.Kp * error_y
            v_z = self.Kp * error_z

            

            # Orientation drift prevention is now handled by the IK solver itself
            # via the "minimize_orientation_drift" cost term, which penalizes angular velocity.
            # This approach is more robust than commanding explicit orientation velocities.
            
            # Orientation control using Rotation vectors (avoids singularities and coupling issues)
            # Create Rotation object for current orientation
            current_rotation = R.from_euler('xyz', [current_a, current_b, current_c])
            
            # Calculate error rotation: R_err = R_target * R_curr_inv
            # This gives the rotation vector in the base frame
            error_rotation = self.initial_rotation * current_rotation.inv()
            rot_vec = error_rotation.as_rotvec()
            
            # Apply P-control to rotation vector
            v_a = self.Kp_angular * rot_vec[0]
            v_b = self.Kp_angular * rot_vec[1]
            v_c = self.Kp_angular * rot_vec[2]
            
            # # Set orientation velocities to zero - let IK solver handle orientation stability
            # v_a = 0.0
            # v_b = 0.0
            # v_c = 0.0


            # Limit velocity for safety
            v_max = 0.05  # 5cm/s for position
            v_x = max(min(v_x, v_max), -v_max)
            v_y = max(min(v_y, v_max), -v_max)
            v_z = max(min(v_z, v_max), -v_max)
            v_a = max(min(v_a, v_max), -v_max)
            v_b = max(min(v_b, v_max), -v_max)
            v_c = max(min(v_c, v_max), -v_max)
            
            # Velocity goal: position movement, no rotation (for now)
            vg = np.zeros(6)
            vg[0] = v_x  # X velocity
            vg[1] = v_y  # Y velocity
            vg[2] = v_z  # Z velocity
            vg[3] = v_a  # A velocity
            vg[4] = v_b  # B velocity
            vg[5] = v_c  # C velocity

            # Manhattan path sequencing
            if self.node.manhattan_enabled and self.node.path_mode != 0:
                xy_err = math.sqrt(error_x**2 + error_y**2)
                rot_err = np.linalg.norm(rot_vec)
                z_err = abs(error_z)
                
                # Tolerances for sequencing
                XY_TOL = 0.005 # 5mm
                ROT_TOL = 0.035 # ~2 degrees
                Z_TOL = 0.005 # 5mm
                
                if self.node.path_mode == 1: # Pick/Approach Order: 1) XY, 2) Angles, 3) Z
                    if xy_err > XY_TOL:
                        vg[2] = 0.0 # Zero Z
                        vg[3] = vg[4] = vg[5] = 0.0 # Zero Rot
                    elif rot_err > ROT_TOL:
                        vg[0] = vg[1] = vg[2] = 0.0 # Zero Translation
                    else:
                        vg[0] = vg[1] = 0.0 # Zero XY
                        vg[3] = vg[4] = vg[5] = 0.0 # Zero Rot
                
                elif self.node.path_mode == 2: # Drop/Depart Order: 1) Z, 2) Angles, 3) XY
                    if z_err > Z_TOL:
                        vg[0] = vg[1] = 0.0 # Zero XY
                        vg[3] = vg[4] = vg[5] = 0.0 # Zero Rot
                    elif rot_err > ROT_TOL:
                        vg[0] = vg[1] = vg[2] = 0.0 # Zero Translation
                    else:
                        vg[2] = 0.0 # Zero Z
                        vg[3] = vg[4] = vg[5] = 0.0 # Zero Rot
            
            # Solve IK
            dt = self.robotState().getSampleTime()
            self.q = self.ik(self.q, vg, dt)
            
            # Update node's current pose for visualization (thread-safe enough for float updates)
            self.update_vis(self.q)

            self.robotCommand().setJointPosition(self.q.astype(np.float32))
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

