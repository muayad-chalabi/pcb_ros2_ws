import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String, Int8
from geometry_msgs.msg import Pose
from wpg_msgs.action import Grip, Release
from wpg_msgs.srv import GetStatus
from scipy.spatial.transform import Rotation as R
import numpy as np
import time
import math

class StateMachine(Node):
    def __init__(self):
        super().__init__('state_machine')

        self.current_state = "RELEASED"
        
        self.state_pub = self.create_publisher(String, '/wpg/state', 10)
        self.target_pos_pub = self.create_publisher(Pose, '/target_pos', 10)
        self.path_mode_pub = self.create_publisher(Int8, '/wpg/path_mode', 10)
        
        # Define pose targets for each z_pos state
        # Copied from original fri_node.py
        self.pose_targets = {
            "p1-DOWN":      {"x": -0.265, "y": -0.364, "z": 0.250},
            "p1-NEUTRAL":   {"x": -0.265, "y": -0.364, "z": 0.350},
            "p1-UP":        {"x": -0.265, "y": -0.364, "z": 0.450},
            "p2-DOWN":      {"x": -0.105, "y": -0.364, "z": 0.250},
            "p2-NEUTRAL":   {"x": -0.105, "y": -0.364, "z": 0.350},
            "p2-UP":        {"x": -0.105, "y": -0.364, "z": 0.450},
            "p3-DOWN":      {"x": -0.265, "y": -0.524, "z": 0.250},
            "p3-NEUTRAL":   {"x": -0.265, "y": -0.524, "z": 0.350},
            "p3-UP":        {"x": -0.265, "y": -0.524, "z": 0.450},
            "p4-DOWN":      {"x": -0.105, "y": -0.524, "z": 0.250},
            "p4-NEUTRAL":   {"x": -0.105, "y": -0.524, "z": 0.350},
            "p4-UP":        {"x": -0.105, "y": -0.524, "z": 0.450},
            "p5-DOWN":      {"x": -0.265, "y": -0.684, "z": 0.250},
            "p5-NEUTRAL":   {"x": -0.265, "y": -0.684, "z": 0.350},
            "p5-UP":        {"x": -0.247, "y": -0.336, "z": 0.760},
            "p6-DOWN":      {"x": -0.265, "y": -0.684, "z": 0.250},
            "p6-NEUTRAL":   {"x": -0.265, "y": -0.684, "z": 0.350},
            "p6-UP":        {"x": -0.247, "y": -0.450, "z": 0.760}
        }
        
        self._action_grip = ActionClient(self, Grip, 'wpg/grip')
        self._action_release = ActionClient(self, Release, 'wpg/release')
        self.status_client = self.create_client(GetStatus, 'wpg/get_status')
        
        # Position reached tracking
        self.current_ee_pose = None
        self.current_target_feedback = None
        
        # Feedback Subscribers
        self.ee_pose_sub = self.create_subscription(Pose, '/wpg/ee_pose', self.ee_pose_callback, 10)
        self.target_feedback_sub = self.create_subscription(Pose, '/wpg/target_feedback', self.target_feedback_callback, 10)
        
        self.arrival_time = None
        self.waiting_for_position = False
        self.waiting_for_grip = False
       
        # Initialize new state variables for the combined state machine
        self.z_pos = "p1-UP" # Start with UP
        self.grip_state = "RELEASED" # Initial grip state
        
        # Timer for state machine updates (10Hz)
        self.create_timer(0.1, self.loop)
        
        # Start first movement
        self.advance_to_next_state()

    def _check_and_advance(self):
        """Check if both position and grip are done, then advance"""
        if not self.waiting_for_position and not self.waiting_for_grip:
            self.get_logger().info('State transition complete. Advancing to next state...')
            # Small delay before next state
            self.delay_timer = self.create_timer(1.0, self._advance_after_delay)

    def ee_pose_callback(self, msg):
        self.current_ee_pose = msg

    def target_feedback_callback(self, msg):
        self.current_target_feedback = msg

    def loop(self):
        # 1. Publish state
        self.publish_state_callback()
        
        # 2. Check arrival
        if not self.waiting_for_position:
            return
            
        if self.current_ee_pose is None or self.current_target_feedback is None:
            return

        # Position Error
        p_target = np.array([self.current_target_feedback.position.x, 
                             self.current_target_feedback.position.y, 
                             self.current_target_feedback.position.z])
        p_curr = np.array([self.current_ee_pose.position.x, 
                           self.current_ee_pose.position.y, 
                           self.current_ee_pose.position.z])
        pos_error = np.linalg.norm(p_target - p_curr)
        
        # Orientation Error
        q_target = self.current_target_feedback.orientation
        q_curr = self.current_ee_pose.orientation
        r_target = R.from_quat([q_target.x, q_target.y, q_target.z, q_target.w])
        r_curr = R.from_quat([q_curr.x, q_curr.y, q_curr.z, q_curr.w])
        rot_error = np.linalg.norm((r_target.inv() * r_curr).as_rotvec())
        
        POS_TOLERANCE = 0.007 # 7mm
        ROT_TOLERANCE = 0.052 # ~3 degrees
        
        if pos_error < POS_TOLERANCE and rot_error < ROT_TOLERANCE:
            if self.arrival_time is None:
                self.arrival_time = time.time()
                self.get_logger().info(f"Target reached (pos_err={pos_error*1000:.2f}mm, rot_err={math.degrees(rot_error):.2f}deg). Waiting 1s...")
            
            if time.time() - self.arrival_time > 1.0:
                self.get_logger().info("Wait complete. Transitioning.")
                self.waiting_for_position = False
                self.arrival_time = None
                self._check_and_advance()
        else:
            self.arrival_time = None

    def _advance_after_delay(self):
        self.delay_timer.cancel()
        self.advance_to_next_state()

    def _position_timeout_callback(self):
        """Called if position is not reached within timeout"""
        self.get_logger().warn(f'Timeout waiting for robot to reach {self.z_pos}. Is FRI connected?')
        # We stay in waiting state, but warn user. 
        # Could optionally retry or abort here.

    def publish_state_callback(self):
        # Publish current gripper state
        msg = String()
        msg.data = self.current_state
        self.state_pub.publish(msg)



    def publish_path_mode(self, mode):
        msg = Int8()
        msg.data = int(mode)
        self.path_mode_pub.publish(msg)

    def advance_to_next_state(self):
        """Advance to next state in sequence"""
        # Define the sequence as (z_state, grip_state) tuples
        # sequence = [
        #     ("p3-UP", "RELEASED"),
        #     ("p3-DOWN", "RELEASED"),
        #     ("p3-DOWN", "GRIPPED"),
        #     ("p3-UP", "GRIPPED"),
        #     ("p4-UP", "GRIPPED"),
        #     ("p4-DOWN", "GRIPPED"),
        #     ("p4-DOWN", "RELEASED"),
        #     ("p4-DOWN", "GRIPPED"),
        #     ("p4-UP", "GRIPPED"),
        #     ("p3-UP", "GRIPPED"),
        #     ("p3-DOWN", "GRIPPED"),
        #     ("p3-DOWN", "RELEASED")
        # ]

        sequence = [
            ("p5-UP", "GRIPPED"),
            ("p6-UP", "GRIPPED")

        ]
        
        # Find current position in sequence
        # Determine the next state based on an internal sequence index
        # This avoids issues if the physical state doesn't perfectly match a sequence step,
        # or if a state appears multiple times in the sequence.
        
        # If this is the first call, or if we need to reset, ensure index is valid.
        if not hasattr(self, 'sequence_idx'):
            self.sequence_idx = 0
        
        # Get the current target state from the sequence
        current_target_z, current_target_grip = sequence[self.sequence_idx]

        # Update the sequence index ONLY if we are already at the target state
        if current_target_z == self.z_pos and current_target_grip == self.grip_state:
            next_index = (self.sequence_idx + 1) % len(sequence)
            self.sequence_idx = next_index
            next_z, next_grip = sequence[self.sequence_idx]
            self.get_logger().info(f'Advancing to next sequence step: ({next_z}, {next_grip})')
        else:
            # If we are not yet at the target state, we should continue trying to reach it.
            next_z, next_grip = current_target_z, current_target_grip
            self.get_logger().info(f'Still working on current sequence step: ({next_z}, {next_grip})')
        
        # Check if Z position needs to change
        if next_z != self.z_pos:
            # Update Z state
            self.z_pos = next_z
            self.get_logger().info(f'Moving to Z position: {self.z_pos}')
            
            # Publish target pose
            if self.z_pos in self.pose_targets:
                pose_msg = Pose()
                target = self.pose_targets[self.z_pos]
                pose_msg.position.x = target["x"]
                pose_msg.position.y = target["y"]
                pose_msg.position.z = target["z"]
                pose_msg.orientation.w = 1.0
                pose_msg.orientation.x = 0.0
                pose_msg.orientation.y = 0.0
                pose_msg.orientation.z = 0.0
                self.target_pos_pub.publish(pose_msg)
                
                # Determine Manhattan path mode based on target Z
                if "DOWN" in self.z_pos:
                    self.publish_path_mode(1) # Approach
                elif "UP" in self.z_pos:
                    self.publish_path_mode(2) # Depart
                else:
                    self.publish_path_mode(0)
            
            # Wait for position to be reached
            self.waiting_for_position = True
            self.arrival_time = None
            return # IMPORTANT: Wait for arrival before checking grip
        
        # Check if grip state needs to change (only if position is already correct)
        if next_grip != self.grip_state:
            self.get_logger().info(f'Changing grip state to {next_grip}...')
            
            # Set waiting flag BEFORE sending goal
            self.waiting_for_grip = True
            
            success = False
            if next_grip == "GRIPPED":
                success = self.send_grip_goal()
            else: # next_grip == "RELEASED"
                success = self.send_release_goal()
            
            if not success:
                self.get_logger().warn("Gripper command failed/skipped. Will retry in next cycle.")
                self.waiting_for_grip = False # Not waiting if we didn't send
                # If we failed to send, we might want to retry or just pretend we are there?
                # For now, let's assume we are there to avoid getting stuck, but warn.
                self.grip_state = next_grip 
        
        # If neither changed (shouldn't happen with this sequence), advance again immediately
        if not z_changed and not grip_changed:
            self.get_logger().debug('No state change needed, advancing again')
            self.retry_timer = self.create_timer(0.1, self._retry_advance)
        
        # If we changed something, we just wait for callbacks to trigger _check_and_advance()

    def _retry_advance(self):
        self.retry_timer.cancel()
        self.advance_to_next_state()

    def send_grip_goal(self):
        if not self._action_grip.server_is_ready():
            self.get_logger().warn('Grip action server not ready. Is gripper driver running?', throttle_duration_sec=5.0)
            # Retry
            self.retry_grip_timer = self.create_timer(2.0, self._retry_grip)
            return False

        goal_msg = Grip.Goal()
        goal_msg.width = 50.0
        goal_msg.force = 40.0
        goal_msg.speed = 50.0
        
        self._send_goal_future = self._action_grip.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.grip_response_callback)
        return True

    def grip_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Grip goal rejected. Retrying...')
            self.retry_grip_timer = self.create_timer(2.0, self._retry_grip)
            return

        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.grip_result_callback)

    def grip_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.get_logger().info('Grip action succeeded. Verifying physical state...')
            # Start polling for physical completion
            self.gripper_poll_timer = self.create_timer(0.5, self.check_grip_status)
        else:
            self.get_logger().error(f'Grip failed: {result.message}. Retrying in 2s...')
            # Retry after delay
            self.retry_grip_timer = self.create_timer(2.0, self._retry_grip)

    def _retry_grip(self):
        self.retry_grip_timer.cancel()
        self.get_logger().info('Retrying Grip...')
        self.send_grip_goal()

    def check_grip_status(self):
        if not self.status_client.service_is_ready():
             self.get_logger().warn('GetStatus service not ready')
             return

        future = self.status_client.call_async(GetStatus.Request())
        future.add_done_callback(self.grip_status_response)

    def grip_status_response(self, future):
        try:
            resp = future.result()
            
            is_stopped = abs(resp.speed) < 1.0 # mm/s
            has_force = resp.force > 5.0 # N
            is_closed = resp.position < 117.0 # mm (max is 118)
            
            if is_stopped and (has_force or is_closed):
                self.get_logger().info(f'Gripper physically gripped. Pos: {resp.position}mm, Force: {resp.force}N')
                self.current_state = "GRIPPED"
                self.grip_state = "GRIPPED"
                self.waiting_for_grip = False
                self.gripper_poll_timer.cancel()
                self._check_and_advance()
            else:
                self.get_logger().debug('Waiting for grip completion...')
                
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')

    def send_release_goal(self):
        if not self._action_release.server_is_ready():
            self.get_logger().warn('Release action server not ready. Is gripper driver running?', throttle_duration_sec=5.0)
            # Retry if server not ready
            self.retry_release_timer = self.create_timer(2.0, self._retry_release)
            return False

        goal_msg = Release.Goal()
        goal_msg.width = 118.0
        goal_msg.speed = 50.0
        
        self._send_goal_future = self._action_release.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.release_response_callback)
        return True

    def release_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Release goal rejected. Retrying...')
            self.retry_release_timer = self.create_timer(2.0, self._retry_release)
            return

        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.release_result_callback)

    def release_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.get_logger().info('Release action succeeded. Verifying physical state...')
            self.gripper_poll_timer = self.create_timer(0.5, self.check_release_status)
        else:
            self.get_logger().error(f'Release failed: {result.message}. Retrying in 2s...')
            self.retry_release_timer = self.create_timer(2.0, self._retry_release)

    def _retry_release(self):
        if hasattr(self, 'retry_release_timer'):
            self.retry_release_timer.cancel()
        self.get_logger().info('Retrying Release...')
        self.send_release_goal()

    def check_release_status(self):
        if not self.status_client.service_is_ready():
             return
        future = self.status_client.call_async(GetStatus.Request())
        future.add_done_callback(self.release_status_response)

    def release_status_response(self, future):
        try:
            resp = future.result()
            
            is_stopped = abs(resp.speed) < 1.0
            is_open = resp.position > 115.0 # Tolerance
            
            if is_stopped and is_open:
                self.get_logger().info(f'Gripper physically released. Pos: {resp.position}mm')
                self.current_state = "RELEASED"
                self.grip_state = "RELEASED"
                self.waiting_for_grip = False
                self.gripper_poll_timer.cancel()
                self._check_and_advance()
            else:
                self.get_logger().debug('Waiting for release completion...')
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')

def main(args=None):
    rclpy.init(args=args)
    node = StateMachine()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
