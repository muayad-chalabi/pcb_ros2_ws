import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Pose
import pyfri as fri
import numpy as np
import sys
import math
import threading
import traceback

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
        
        # Target pose subscription
        self.target_pose = None
        self.subscription = self.create_subscription(
            Pose,
            '/target_pos',
            self.target_pose_callback,
            10)
        
        # Publisher for position reached status
        self.position_reached_pub = self.create_publisher(String, '/wpg/position_reached', 10)
            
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

    def target_pose_callback(self, msg):
        self.target_pose = msg
        self.get_logger().info(f'Received target pose: x={msg.position.x:.3f}, y={msg.position.y:.3f}, z={msg.position.z:.3f}')
        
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
        
        # Setup FK function using CasADi
        import casadi as ca
        q_sym = ca.SX.sym('q', self.ik.robot.ndof)
        p_sym = self.ik.robot.get_global_link_position("lbr_link_ee", q_sym)
        self.fk_func = ca.Function('fk', [q_sym], [p_sym])
        
        # Initialization flag to track if initial pose has been set
        self.initialized = False
        self.initial_p_z = None
        self.initial_x = None
        self.initial_y = None
        
        # Track computed absolute target from relative poses
        self.computed_target_x = None
        self.computed_target_y = None
        self.computed_target_z = None
        self.last_relative_pose_id = None  # Track when new relative pose arrives

    def monitor(self):
        pass

    def onStateChange(self, old_state, new_state):
        self.node.get_logger().info(f"FRI State changed from {old_state} to {new_state}")
        
        if new_state == fri.ESessionState.MONITORING_READY:
            self.q = None
            self.initialized = False  # Reset initialization flag

    def waitForCommand(self):
        self.q = self.robotState().getIpoJointPosition()
        self.robotCommand().setJointPosition(self.q.astype(np.float32))
        
        # Initialize all initial values (not just Z)
        if not hasattr(self, 'initialized') or not self.initialized:
             p_curr = self.fk_func(self.q)
             self.initial_x = float(p_curr[0])
             self.initial_y = float(p_curr[1])
             self.initial_p_z = float(p_curr[2])
             self.initial_pose = np.array(p_curr).flatten()  # Convert CasADi DM to numpy
             self.initialized = True
             self.node.get_logger().info(f"Initial pose set: x={self.initial_x:.4f}, y={self.initial_y:.4f}, z={self.initial_p_z:.4f}")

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
            
            # Get current end-effector pose
            p_curr = self.fk_func(self.q)
            current_x = float(p_curr[0])
            current_y = float(p_curr[1])
            current_z = float(p_curr[2])
            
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
            
            # Limit velocity for safety
            v_max = 0.05  # 5cm/s
            v_x = max(min(v_x, v_max), -v_max)
            v_y = max(min(v_y, v_max), -v_max)
            v_z = max(min(v_z, v_max), -v_max)
            
            # Velocity goal: position movement, no rotation (for now)
            vg = np.zeros(6)
            vg[0] = v_x  # X velocity
            vg[1] = v_y  # Y velocity
            vg[2] = v_z  # Z velocity
            # vg[3:6] = 0  # No rotation
            
            # Solve IK
            dt = self.robotState().getSampleTime()
            self.q = self.ik(self.q, vg, dt)
            
            self.robotCommand().setJointPosition(self.q.astype(np.float32))
        except Exception as e:
            self.node.get_logger().error(f'Error in command(): {e}')
            self.node.get_logger().error(f'Traceback:\\n{traceback.format_exc()}')
            # Hold current position on error
            if self.q is not None:
                self.robotCommand().setJointPosition(self.q.astype(np.float32))

def main(args=None):
    rclpy.init(args=args)
    node = FRINode()
    
    if not node.success:
        node.get_logger().error('FRI connection failed. Exiting.')
        node.destroy_node()
        rclpy.shutdown()
        return 1
    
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
        # Signal FRI loop to stop
        node.fri_running = False
        
        # Wait for thread to finish (allow last step to complete)
        if fri_thread.is_alive():
            fri_thread.join(timeout=2.0)
            
        # Now disconnect
        try:
            node.app.disconnect()
        except Exception as e:
            node.get_logger().warn(f"Error disconnecting: {e}")
        
        node.destroy_node()
        rclpy.shutdown()
        node.get_logger().info('Goodbye')
        return 0

if __name__ == '__main__':
    sys.exit(main() or 0)

