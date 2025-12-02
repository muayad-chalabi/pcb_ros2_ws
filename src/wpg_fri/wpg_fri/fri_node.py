import rclpy
from rclpy.node import Node
from std_msgs.msg import String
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
        
        # State subscription
        self.z_state = "p1-NEUTRAL"
        self.subscription = self.create_subscription(
            String,
            '/wpg/z_state',
            self.z_state_callback,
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

    def z_state_callback(self, msg):
        if self.z_state != msg.data:
            self.z_state = msg.data
            self.get_logger().info(f'Received Z-State: {self.z_state}')
        else:
            self.get_logger().debug(f'Received Z-State: {self.z_state}')
        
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
            
            # Define full pose targets for each state
            # Format: [x, y, z, roll, pitch, yaw] in meters and radians
            # Tool frame: 'WPG_plus_ZED', TCP: 'TCP/zero_at_ground', base: 'world'
            pose_targets = {
                "p1-DOWN": {
                    "position": [-0.300, None, 0.250],  # None means keep current/initial
                    "orientation": [None, None, None]  # None means keep current/initial
                },
                "p1-NEUTRAL": {
                    "position": [-0.300, None, 0.350],
                    "orientation": [None, None, None]
                },
                "p1-UP": {
                    "position": [-0.300, None, 0.450],
                    "orientation": [None, None, None]
                },
                "p2-DOWN": {
                    "position": [-0.050, None, 0.250],  # None means keep current/initial
                    "orientation": [None, None, None]  # None means keep current/initial
                },
                "p2-NEUTRAL": {
                    "position": [-0.050, None, 0.350],
                    "orientation": [None, None, None]
                },
                "p2-UP": {
                    "position": [-0.050, None, 0.450],
                    "orientation": [None, None, None]
                }
            }
            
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
            
            # Get target pose for current state
            state_config = pose_targets.get(self.node.z_state, pose_targets["p1-NEUTRAL"])
            
            # Build target position (use initial values for None entries)
            # Note: initial values are guaranteed to be set by this point
            target_x = state_config["position"][0] if state_config["position"][0] is not None else self.initial_x
            target_y = state_config["position"][1] if state_config["position"][1] is not None else self.initial_y
            target_z = state_config["position"][2] if state_config["position"][2] is not None else self.initial_p_z
            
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
            
            if position_error < position_tolerance:
                # Position reached - publish status
                if not hasattr(self, '_last_reached_state') or self._last_reached_state != self.node.z_state:
                    msg = String()
                    msg.data = self.node.z_state
                    self.node.position_reached_pub.publish(msg)
                    self._last_reached_state = self.node.z_state
                    self.node.get_logger().debug(f"Position reached for state: {self.node.z_state}")
            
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

