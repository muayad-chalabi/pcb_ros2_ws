import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String
from geometry_msgs.msg import Pose
from wpg_msgs.action import Grip, Release
from wpg_msgs.srv import GetStatus

class StateMachine(Node):
    def __init__(self):
        super().__init__('state_machine')

        self.current_state = "RELEASED"
        
        self.state_pub = self.create_publisher(String, '/wpg/state', 10)
        self.target_pos_pub = self.create_publisher(Pose, '/target_pos', 10)
        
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
        
        # Position reached tracking (using timer-based approach since fri_node no longer publishes position_reached)
        self.position_check_timer = None
        
        # Initialize new state variables for the combined state machine
        self.z_pos = "p1-UP" # Start with UP
        self.grip_state = "RELEASED" # Initial grip state
        
        # Timer for publishing state (10Hz)
        self.publish_timer = self.create_timer(0.1, self.publish_state_callback)
        
        # Don't use timer - advance on position reached instead
        # self.cycle_timer = self.create_timer(5.0, self.cycle_z_grip_state) # Renamed to reflect new logic
        
        # Track if we're waiting for position
        self.waiting_for_position = False
        self.waiting_for_grip = False
        
        self.get_logger().info(f'State Machine started. Initial state: Z={self.z_pos}, Grip={self.grip_state}')
        
        # Start first movement
        self.advance_to_next_state()

    def _check_and_advance(self):
        """Check if both position and grip are done, then advance"""
        if not self.waiting_for_position and not self.waiting_for_grip:
            self.get_logger().info('State transition complete. Advancing to next state...')
            # Small delay before next state
            self.delay_timer = self.create_timer(1.0, self._advance_after_delay)

    def position_reached_callback(self):
        """Timer-based position reached check (since fri_node no longer publishes position_reached)"""
        # Assume position is reached after timeout
        if self.waiting_for_position:
            self.waiting_for_position = False
            self.get_logger().info('Position movement time elapsed')
            if self.position_check_timer:
                self.position_check_timer.cancel()
            self._check_and_advance()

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
        
        # Initialize self.sequence_idx in __init__ to 0 if not already done.
        # e.g., self.sequence_idx = 0 
        
        # If this is the first call, or if we need to reset, ensure index is valid.
        if not hasattr(self, 'sequence_idx'):
            self.sequence_idx = 0
        
        # Always advance to the next step in the sequence
        next_index = (self.sequence_idx + 1) % len(sequence)
        
        # Update the sequence index for the next iteration
        self.sequence_idx = next_index


        # try:
        #     current_index = sequence.index(current_combined_state)
        #     next_index = (current_index + 1) % len(sequence)
        # except ValueError:
        #     self.get_logger().warn(f'Current combined state {current_combined_state} not found in sequence. Starting from beginning.')
        #     next_index = 0
        
        # Get next state
        next_z, next_grip = sequence[next_index]
        
        self.get_logger().info(f'Advancing to ({next_z}, {next_grip})')
        
        z_changed = False
        grip_changed = False
        
        # Check if Z position needs to change
        if next_z != self.z_pos:
            z_changed = True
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
            
            # Wait for position to be reached (using timer)
            self.waiting_for_position = True
            
            # Start position check timer (3 seconds to reach position)
            if self.position_check_timer:
                self.position_check_timer.cancel()
            self.position_check_timer = self.create_timer(3.0, self.position_reached_callback)
        
        # Check if grip state needs to change
        if next_grip != self.grip_state:
            grip_changed = True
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
