import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from zed_msgs.msg import PlaneStamped

class CameraStateMachine(Node):
    def __init__(self):
        super().__init__('camera_state_machine')
        
        # Publisher for target pose
        self.target_pos_pub = self.create_publisher(Pose, '/target_pos', 10)
        
        # Subscriber for plane detections
        self.plane_sub = self.create_subscription(
            PlaneStamped,
            '/zed/zed_node/plane',
            self.plane_callback,
            10)
        
        # Current target pose (initialized to None)
        self.current_target = None
        
        # Timer for continuous publishing (10Hz)
        self.publish_timer = self.create_timer(0.1, self.publish_target_callback)
        
        self.get_logger().info('Camera State Machine started. Waiting for plane detections on /plane...')
    
    def plane_callback(self, msg):
        """Called when a new plane is detected"""
        # Extract plane center in camera frame
        # We'll use this as a RELATIVE offset from current TCP position
        delta_x = msg.center.x
        delta_y = msg.center.y
        delta_z = msg.center.z
        
        self.get_logger().info(f'Plane detected - Camera frame delta: x={delta_x:.3f}, y={delta_y:.3f}, z={delta_z:.3f}')
        
        # Create target pose with camera frame offsets
        # The FRI node will add these to current TCP position
        # We use a special convention: orientation.w = -1.0 means "relative offset mode"
        target_pose = Pose()
        target_pose.position.x = float(delta_x)
        target_pose.position.y = float(delta_y)
        target_pose.position.z = 0.0  # Still maintain current Z (don't move in Z)
        
        # Special quaternion: w=-1.0 signals "relative offset mode"
        target_pose.orientation.w = -1.0
        target_pose.orientation.x = 0.0
        target_pose.orientation.y = 0.0
        target_pose.orientation.z = 0.0
        
        # Update current target
        self.current_target = target_pose
        
        self.get_logger().info(f'Updated target delta (camera frame): x={delta_x:.3f}, y={delta_y:.3f}, z=0.0 (maintain current)')
    
    def publish_target_callback(self):
        """Continuously publish the current target pose"""
        if self.current_target is not None:
            self.target_pos_pub.publish(self.current_target)
            self.get_logger().debug('Published target pose')
        else:
            # Publish sentinel pose (NaN values = stay at current position)
            sentinel_pose = Pose()
            sentinel_pose.position.x = float('nan')
            sentinel_pose.position.y = float('nan')
            sentinel_pose.position.z = float('nan')
            sentinel_pose.orientation.w = 1.0
            sentinel_pose.orientation.x = 0.0
            sentinel_pose.orientation.y = 0.0
            sentinel_pose.orientation.z = 0.0
            self.target_pos_pub.publish(sentinel_pose)
            self.get_logger().debug('Published sentinel pose (no target - stay at current position)')


def main(args=None):
    rclpy.init(args=args)
    node = CameraStateMachine()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
