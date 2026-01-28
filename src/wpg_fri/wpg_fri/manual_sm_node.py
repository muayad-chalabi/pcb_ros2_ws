#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PointStamped, Pose, WrenchStamped
from std_msgs.msg import Int8, Bool
from wpg_msgs.action import Grip, Release, Home
from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs
from scipy.spatial.transform import Rotation as R
import sys
import threading
import time
import math
import numpy as np

class ManualStateMachine(Node):
    def __init__(self):
        super().__init__('manual_state_machine')
        
        # State definitions
        self.STATE_INITIALIZING = "INITIALIZING"
        self.STATE_HOMING = "HOMING"
        self.STATE_PICK_READY = "PICK_READY"
        self.STATE_MOVING_TO_PICK = "MOVING_TO_PICK"
        self.STATE_GRIPPING = "GRIPPING"
        self.STATE_RETRACTING_PICK = "RETRACTING_PICK"
        self.STATE_DROP_READY = "DROP_READY"
        self.STATE_MOVING_TO_DROP = "MOVING_TO_DROP"
        self.STATE_RELEASING = "RELEASING"
        self.STATE_RETRACTING_DROP = "RETRACTING_DROP"
        self.STATE_PRE_HOME_RELEASE = "PRE_HOME_RELEASE"
        
        self.state = self.STATE_INITIALIZING
        self.get_logger().info(f"State Machine Initialized. Current State: {self.state}")
        
        # Action Clients
        self._action_client_grip = ActionClient(self, Grip, 'wpg/grip')
        self._action_client_release = ActionClient(self, Release, 'wpg/release')
        self._action_client_home = ActionClient(self, Home, 'wpg/home')
        
        # Publishers
        self.target_pub = self.create_publisher(Pose, '/target_pos', 10)
        self.freeze_pub = self.create_publisher(Bool, '/wpg/freeze_cloud', 10)
        self.path_mode_pub = self.create_publisher(Int8, '/wpg/path_mode', 10)
        self.gripped_pub = self.create_publisher(Bool, '/wpg/is_gripped', 10)
        
        # Subscribers
        self.clicked_point_sub = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.clicked_point_callback,
            10)
            
        # Feedback Subscribers
        self.ee_pose_sub = self.create_subscription(Pose, '/wpg/ee_pose', self.ee_pose_callback, 10)
        self.target_feedback_sub = self.create_subscription(Pose, '/wpg/target_feedback', self.target_feedback_callback, 10)
        self.fri_state_sub = self.create_subscription(Int8, '/wpg/fri_state', self.fri_state_callback, 10)
        
        # Wrench subscriber for contact detection
        self.wrench_sub = self.create_subscription(WrenchStamped, '/wpg/ee_original_wrench', self.wrench_callback, 10)
        
        # Parameters for Early Drop
        self.declare_parameter('early_drop_enabled', True)
        self.declare_parameter('force_threshold_z', 10.0) # Newtons
        
        self.early_drop_enabled = self.get_parameter('early_drop_enabled').value
        self.force_threshold_z = self.get_parameter('force_threshold_z').value
        
        self.current_ee_pose = None
        self.current_target_feedback = None
        self.fri_state = -1
        self.arrival_time = None
        self.last_freeze_state = None
        self.is_gripped = False
        self.last_gripped_state = None


            
        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Robot Parameters


        self.gripper_height = 0.214 # Height above point to place EE (same as fri_node default)
        self.contact_height = 0.030 # how low the gripper drops below the surface when gripping / dropping
        self.drop_height = 0.075 # how high the gripper stays above the surface when dropping
        
        # Check for action servers
        self.get_logger().info("Waiting for gripper action servers...")
        # Don't block init, check in loop or just when needed
        
        # Last target to check if reached
        self.last_target_feedback_time = 0
        self.current_target = None
        self.last_move_time = 0
        
        # Timer for state machine updates (e.g. checking if robot reached target)
        self.create_timer(0.05, self.loop)

    def ee_pose_callback(self, msg):
        self.current_ee_pose = msg

    def target_feedback_callback(self, msg):
        self.current_target_feedback = msg
        self.last_target_feedback_time = time.time()
        
    def publish_freeze(self, active):
        if active != self.last_freeze_state:
            self.last_freeze_state = active
            msg = Bool()
            msg.data = active
            self.freeze_pub.publish(msg)
        
    def fri_state_callback(self, msg):
        self.fri_state = msg.data

    def wrench_callback(self, msg):
        # Update param values in case they were changed via ros2 param set
        self.early_drop_enabled = self.get_parameter('early_drop_enabled').value
        self.force_threshold_z = self.get_parameter('force_threshold_z').value
        
        if not self.early_drop_enabled:
            return
            
        if self.state == self.STATE_MOVING_TO_DROP:
            # Force.z in lbr_link_0 frame (Global)
            force_z = msg.wrench.force.z
            
            if force_z > self.force_threshold_z:
                self.get_logger().info(f"CONTACT DETECTED (Fz={force_z:.2f}N > {self.force_threshold_z:.2f}N). Triggering EARLY DROP with Safe Halt!")
                
                # Use NaN Sentinel to halt robot immediately without jumps
                halt_msg = Pose()
                halt_msg.position.x = float('nan')
                halt_msg.position.y = float('nan')
                halt_msg.position.z = float('nan')
                self.target_pub.publish(halt_msg)
                
                self.state = self.STATE_RELEASING
                self.send_release_goal()

    def publish_path_mode(self, mode):
        msg = Int8()
        msg.data = int(mode)
        self.path_mode_pub.publish(msg)

    def publish_gripped(self, gripped):
        if gripped != self.last_gripped_state:
            self.last_gripped_state = gripped
            msg = Bool()
            msg.data = gripped
            self.gripped_pub.publish(msg)



    def clicked_point_callback(self, msg):
        self.get_logger().info(f"Clicked Point Received in state: {self.state}")
        
        if self.state == self.STATE_PICK_READY:
            self.handle_pick_click(msg)
        elif self.state == self.STATE_DROP_READY:
            self.handle_drop_click(msg)
        else:
            self.get_logger().warn(f"Ignoring click, busy in state: {self.state}")

    def transform_point(self, point_stamped):
        try:
            # Transform point to robot base frame (lbr_link_0)
            transform = self.tf_buffer.lookup_transform('lbr_link_0', point_stamped.header.frame_id, rclpy.time.Time())
            p_transformed = tf2_geometry_msgs.do_transform_point(point_stamped, transform)
            return p_transformed.point
        except Exception as e:
            self.get_logger().error(f"TF Error: {e}")
            return None

    def construct_pose(self, x, y, z):
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = z
        
        # Fixed Orientation (Vertical down-ish, copying from fri_node default behavior)
        # Using a default orientation that looks down/forward
        # fri_node used: roll=-3.1312, pitch=0.0085, yaw=1.5492
        # Let's use a standard "pointer down" orientation or keep it simple.
        # Actually, fri_node keeps the CURRENT orientation. 
        # But here we might want to enforce a picking orientation.
        # For now, let's try to pass the position and keep orientation consistent if possible.
        # But we don't know the current robot orientation easily without subscribing to TF or feedback.
        # Let's assume a fixed orientation for pick/place is safer than keeping random one.
        
        # Standard vertical pick orientation for IIWA often looks like:
        # Rotated 180 around X (facing down)
        r = R.from_euler('xyz', [3.14159, 0, 0]) 
        # Or copying the one from the logs which works: roll=-3.14, pitch=0, yaw=1.57 (approx)
        r = R.from_euler('xyz', [-3.1313, 0.0085, 1.5493])
        quat = r.as_quat()
        
        pose.orientation.x = quat[0]
        pose.orientation.y = quat[1]
        pose.orientation.z = quat[2]
        pose.orientation.w = quat[3]
        
        return pose

    def handle_pick_click(self, msg):
        target_point = self.transform_point(msg)
        if target_point:
            self.get_logger().info(f"Moving to PICK at: {target_point.x:.3f}, {target_point.y:.3f}, {target_point.z:.3f}")
            
            # Create pose            
            target_point.z = max(target_point.z + self.gripper_height - self.contact_height, self.gripper_height)
            target_pose = self.construct_pose(target_point.x, target_point.y, target_point.z)
            
            # Publish
            self.target_pub.publish(target_pose)
            self.publish_path_mode(1) # Mode 1: Approach (XY -> Rot -> Z)
            self.current_target = target_pose
            self.arrival_time = None # Reset arrival timer
            
            self.state = self.STATE_MOVING_TO_PICK

    def handle_drop_click(self, msg):
        target_point = self.transform_point(msg)
        if target_point:
            self.get_logger().info(f"Moving to DROP at: {target_point.x:.3f}, {target_point.y:.3f}, {target_point.z:.3f}")
            
            # Create pose
            target_point.z = max(target_point.z + self.gripper_height - self.contact_height/2 + self.drop_height, self.gripper_height)
            target_pose = self.construct_pose(target_point.x, target_point.y, target_point.z)
            
            # Publish
            self.target_pub.publish(target_pose)
            self.publish_path_mode(1) # Mode 1: Approach (XY -> Rot -> Z)
            self.current_target = target_pose
            self.arrival_time = None # Reset arrival timer
            
            self.state = self.STATE_MOVING_TO_DROP


    def send_grip_goal(self):
        goal_msg = Grip.Goal()
        goal_msg.width = 118.0 # Open width before grip? No, grip closes.
        goal_msg.force = 50.0 # N
        goal_msg.speed = 100.0 # mm/s
        
        self.get_logger().info("Sending GRIP command...")
        self._action_client_grip.wait_for_server()
        self._send_goal_future = self._action_client_grip.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.grip_response_callback)

    def grip_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Grip goal rejected')
            self.state = self.STATE_PICK_READY # Reset on fail
            return

        self.get_logger().info('Grip goal accepted')
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.grip_result_callback)

    def grip_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.get_logger().info(f"Grip Success: {result.message}")
            self.is_gripped = True
            time.sleep(1.0) # Wait for grip to stabilize
            self.get_logger().info("Retracting UP 400mm...")
            
            # Retract logic
            if self.current_target:
                new_target = self.construct_pose(-0.225, -0.286, 0.702)
                self.target_pub.publish(new_target)
                self.publish_path_mode(2) # Mode 2: Depart (Z -> Rot -> XY)
                self.current_target = new_target
                
                self.state = self.STATE_RETRACTING_PICK
                self.arrival_time = None
            else:
                self.state = self.STATE_DROP_READY
            
            self.get_logger().info(f"State -> {self.state}")
        else:
            self.get_logger().error(f"Grip Failed: {result.message}")
            self.state = self.STATE_PICK_READY # Reset/Retry?

    def send_release_goal(self):
        goal_msg = Release.Goal()
        goal_msg.width = 118.0 # Open full
        goal_msg.speed = 100.0
        
        self.get_logger().info("Sending RELEASE command...")
        self._action_client_release.wait_for_server()
        self._send_goal_future = self._action_client_release.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.release_response_callback)

    def release_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Release goal rejected')
            self.state = self.STATE_DROP_READY # Reset on fail, keep object?
            return

        self.get_logger().info('Release goal accepted')
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.release_result_callback)

    def release_result_callback(self, future):
        result = future.result().result
        if result.success:
           self.get_logger().info(f"Release Success: {result.message}")
           self.is_gripped = False
           time.sleep(1.0) # Wait for release to stabilize
           self.get_logger().info("Retracting UP 400mm...")
           
           # Retract logic
           if self.current_target:
               new_target = self.construct_pose(-0.225, -0.286, 0.702)
               self.target_pub.publish(new_target)
               self.publish_path_mode(2) # Mode 2: Depart (Z -> Rot -> XY)
               self.current_target = new_target
               
               self.state = self.STATE_RETRACTING_DROP
               self.arrival_time = None
           elif self.state == self.STATE_PRE_HOME_RELEASE:
               self.get_logger().info("Pre-Home Release Complete. Performing Home...")
               self.send_home_goal()
               self.state = self.STATE_HOMING
           else:
               self.state = self.STATE_PICK_READY
        else:
            if self.state == self.STATE_PRE_HOME_RELEASE:
                self.get_logger().info("Pre-Home Release failed. Performing Home...")
                self.send_home_goal()
                self.state = self.STATE_HOMING
            else:
                self.get_logger().error(f"Release Failed: {result.message}")
                self.state = self.STATE_DROP_READY # Retry release?


    def send_home_goal(self):
        goal_msg = Home.Goal()
        
        self.get_logger().info("Sending HOME command...")
        self._action_client_home.wait_for_server()
        self._send_goal_future = self._action_client_home.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.home_response_callback)

    def home_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Home goal rejected')
            self.state = self.STATE_INITIALIZING # Retry?
            return

        self.get_logger().info('Home goal accepted')
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.home_result_callback)

    def home_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.get_logger().info(f"Home Success: {result.message}")
            time.sleep(1.0)
            self.get_logger().info("Homing Complete. Ready.")
            self.state = self.STATE_PICK_READY
        else:
            self.get_logger().error(f"Home Failed: {result.message}")
            self.state = self.STATE_INITIALIZING # Retry?

    def loop(self):
        # State machine logic that runs periodically
        self.publish_freeze(self.state != self.STATE_PICK_READY and self.state != self.STATE_DROP_READY)
        self.publish_gripped(self.is_gripped)
        
        MOVING_STATES = [
            self.STATE_MOVING_TO_PICK, 
            self.STATE_RETRACTING_PICK,
            self.STATE_MOVING_TO_DROP, 
            self.STATE_RETRACTING_DROP,
            self.STATE_GRIPPING, 
            self.STATE_RELEASING
        ]
        
        # 0. Watchdog/Reset using explicit FRI State
        # FRI States: 0=IDLE, 1=MON_WAIT, 2=MON_READY, 3=CMD_WAIT, 4=CMD_ACTIVE
        # Ideally we want to be in 4 (CMD_ACTIVE) for moving.
        # If we drop below 3 (CMD_WAIT), we definitely lost command ability.
        
        if self.fri_state != -1 and self.fri_state < 3: # 3 is COMMANDING_WAIT
             # We are not in commanding mode.
             if self.state != self.STATE_PICK_READY and self.state != self.STATE_DROP_READY and self.state != self.STATE_INITIALIZING:
                 self.get_logger().warn(f"FRI State {self.fri_state} detected (Not Commanding). Resetting.")
                 
                 if self.state in MOVING_STATES:
                     if self.state == self.STATE_MOVING_TO_PICK:
                         self.state = self.STATE_PICK_READY
                     elif self.state == self.STATE_RETRACTING_PICK:
                         self.state = self.STATE_DROP_READY
                     elif self.state == self.STATE_MOVING_TO_DROP:
                         self.state = self.STATE_DROP_READY
                     elif self.state == self.STATE_RETRACTING_DROP:
                         self.state = self.STATE_PICK_READY
                     else:
                         # Default fallback
                         self.state = self.STATE_PICK_READY

                     self.get_logger().warn(f"Resetting State -> {self.state}")
                     self.current_target = None
                     self.arrival_time = None
        
        # 1. Initialization Handling
        if self.state == self.STATE_INITIALIZING:
            # Throttle log
            if int(time.time()) % 2 == 0:
                 self.get_logger().info(f"Waiting for FRI State >= 3. Current: {self.fri_state}", throttle_duration_sec=2.0)
            
            if self.fri_state >= 3: # Wait for commanding active/wait
                self.get_logger().info("System Ready. Performing Initial Release before Home...")
                self.send_release_goal()
                self.state = self.STATE_PRE_HOME_RELEASE
                return

        # Total Pose Error Check
        # We look at the target feedback (what FRI is trying to reach) vs current EE pose.
        
        if self.current_ee_pose is None or self.current_target_feedback is None:
            return

        # 1. Position Error
        p_target = np.array([self.current_target_feedback.position.x, 
                             self.current_target_feedback.position.y, 
                             self.current_target_feedback.position.z])
        p_curr = np.array([self.current_ee_pose.position.x, 
                           self.current_ee_pose.position.y, 
                           self.current_ee_pose.position.z])
        pos_error = np.linalg.norm(p_target - p_curr)
        
        # 2. Orientation Error
        q_target = self.current_target_feedback.orientation
        q_curr = self.current_ee_pose.orientation
        r_target = R.from_quat([q_target.x, q_target.y, q_target.z, q_target.w])
        r_curr = R.from_quat([q_curr.x, q_curr.y, q_curr.z, q_curr.w])
        rot_error = np.linalg.norm((r_target.inv() * r_curr).as_rotvec())
        
        POS_TOLERANCE = 0.005 # 5mm (slightly relaxed from 5mm)
        ROT_TOLERANCE = 0.1 # ~3 degrees (slightly relaxed from 2)
        
        # Helper for common arrival logic
        if self.state in MOVING_STATES:
            # Diagnostic log (throttled to 1Hz)
            if int(time.time()) % 1 == 0:
                self.get_logger().info(f"Moving... Error: pos={pos_error*1000:.1f}mm, rot={math.degrees(rot_error):.1f}deg", throttle_duration_sec=1.0)

            if pos_error < POS_TOLERANCE and rot_error < ROT_TOLERANCE:
                if self.arrival_time is None:
                    self.arrival_time = time.time()
                    self.get_logger().info(f"Target reached (pos_err={pos_error*1000:.2f}mm, rot_err={math.degrees(rot_error):.2f}deg). Waiting 1s...")
                
                if time.time() - self.arrival_time > 1.0:
                    self.get_logger().info("Wait complete. Triggering action.")
                    self.handle_arrival()
                    self.arrival_time = None # Clear for next move
            else:
                # Reset arrival time if we drift out of tolerance
                self.arrival_time = None

    def handle_arrival(self):
        # Action based on state
        if self.state == self.STATE_MOVING_TO_PICK:
             self.state = self.STATE_GRIPPING
             self.send_grip_goal()
        elif self.state == self.STATE_RETRACTING_PICK:
             self.state = self.STATE_DROP_READY
             self.publish_path_mode(0)
             self.get_logger().info("Retraction complete. Ready to Drop.")
        elif self.state == self.STATE_MOVING_TO_DROP:
             self.state = self.STATE_RELEASING
             self.send_release_goal()
        elif self.state == self.STATE_RETRACTING_DROP:
             self.state = self.STATE_PICK_READY
             self.publish_path_mode(0) # Back to normal or idle
             self.get_logger().info("Retraction complete. Ready to Pick.")


def main(args=None):
    rclpy.init(args=args)
    node = ManualStateMachine()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
