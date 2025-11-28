import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String
from wpg_msgs.action import Grip, Release

class StateMachine(Node):
    def __init__(self):
        super().__init__('state_machine')

        self.current_state = "RELEASED"
        
        self.state_pub = self.create_publisher(String, '/wpg/state', 10)
        self.z_state_pub = self.create_publisher(String, '/wpg/z_state', 10)
        
        self._action_grip = ActionClient(self, Grip, 'wpg/grip')
        self._action_release = ActionClient(self, Release, 'wpg/release')
        
        # Subscriber for position reached feedback
        self.position_reached_sub = self.create_subscription(
            String,
            '/wpg/position_reached',
            self.position_reached_callback,
            10)
        
        # Initialize new state variables for the combined state machine
        self.z_pos = "UP" # Start with UP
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

    def position_reached_callback(self, msg):
        """Called when FRI node reports position reached"""
        reached_state = msg.data
        self.get_logger().info(f'Position reached callback: {reached_state}')
        
        if self.waiting_for_position and reached_state == self.z_pos:
            self.waiting_for_position = False
            self.get_logger().info('Position reached! Advancing to next state...')
            # Small delay before next state
            self.create_timer(1.0, self.advance_to_next_state)

    def publish_state_callback(self):
        # Publish current states
        msg = String()
        msg.data = self.current_state
        self.state_pub.publish(msg)

        z_msg = String()
        z_msg.data = self.z_pos # Use new z_pos
        self.z_state_pub.publish(z_msg)

    def advance_to_next_state(self):
        """Advance to next state in sequence"""
        # Define the sequence as (z_state, grip_state) tuples
        sequence = [
            ("UP", "RELEASED"),
            ("DOWN", "RELEASED"),
            ("DOWN", "GRIPPED"),
            ("UP", "GRIPPED"),
            ("DOWN", "GRIPPED"),
            ("DOWN", "RELEASED")
        ]
        
        # Find current position in sequence
        current_combined_state = (self.z_pos, self.grip_state)
        try:
            current_index = sequence.index(current_combined_state)
            next_index = (current_index + 1) % len(sequence)
        except ValueError:
            # If current state not in sequence, start from beginning
            self.get_logger().warn(f'Current combined state {current_combined_state} not found in sequence. Starting from beginning.')
            next_index = 0
        
        # Get next state
        next_z, next_grip = sequence[next_index]
        
        self.get_logger().info(f'Advancing from ({self.z_pos}, {self.grip_state}) to ({next_z}, {next_grip})')
        
        # Check if Z position needs to change
        if next_z != self.z_pos:
            # Update Z state
            self.z_pos = next_z
            self.get_logger().info(f'Moving to Z position: {self.z_pos}')
            
            # Publish Z state
            z_msg = String()
            z_msg.data = self.z_pos
            self.z_state_pub.publish(z_msg)
            
            # Wait for position to be reached
            self.waiting_for_position = True
        
        # Check if grip state needs to change
        if next_grip != self.grip_state:
            # Update grip state
            self.get_logger().info(f'Changing grip state to {next_grip}...')
            if next_grip == "GRIPPED":
                self.send_grip_goal()
            else: # next_grip == "RELEASED"
                self.send_release_goal()
            
            self.grip_state = next_grip
        
        # If neither changed (shouldn't happen with this sequence), advance again
        if next_z == self.z_pos and next_grip == self.grip_state:
            self.get_logger().warn('No state change needed, advancing again')
            self.create_timer(0.1, self.advance_to_next_state)

    def send_grip_goal(self):
        if not self._action_grip.server_is_ready():
            self.get_logger().warn('Grip action server not ready, skipping grip command.')
            # We still update state to simulate success for testing if needed, 
            # or just stay in RELEASED. 
            # If we stay in RELEASED, we will keep trying to GRIP every 5s.
            # Let's just return and try again next time.
            return

        goal_msg = Grip.Goal()
        goal_msg.width = 50.0
        goal_msg.force = 40.0
        goal_msg.speed = 50.0
        
        self._send_goal_future = self._action_grip.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.grip_response_callback)

    def grip_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Grip goal rejected')
            return

        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.grip_result_callback)

    def grip_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.current_state = "GRIPPED"
            self.get_logger().info('State updated to: GRIPPED')
        else:
            self.get_logger().error(f'Grip failed: {result.message}')

    def send_release_goal(self):
        if not self._action_release.server_is_ready():
            self.get_logger().warn('Release action server not ready, skipping release command.')
            return

        goal_msg = Release.Goal()
        goal_msg.width = 118.0
        goal_msg.speed = 50.0
        
        self._send_goal_future = self._action_release.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.release_response_callback)

    def release_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Release goal rejected')
            return

        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.release_result_callback)

    def release_result_callback(self, future):
        result = future.result().result
        if result.success:
            self.current_state = "RELEASED"
            self.get_logger().info('State updated to: RELEASED')
        else:
            self.get_logger().error(f'Release failed: {result.message}')

def main(args=None):
    rclpy.init(args=args)
    node = StateMachine()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
