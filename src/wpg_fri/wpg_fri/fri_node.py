import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import pyfri as fri
import numpy as np
import sys
import math
import threading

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
        self.z_state = "NEUTRAL"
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
        self.z_state = msg.data
        self.get_logger().info(f'Received Z-State: {self.z_state}')
        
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
        
        self.initial_p_z = None
        self.initial_x = None
        self.initial_y = None

    def monitor(self):
        pass

    def onStateChange(self, old_state, new_state):
        self.node.get_logger().info(f"FRI State changed from {old_state} to {new_state}")
        
        if new_state == fri.ESessionState.MONITORING_READY:
            self.q = None
            self.initial_p_z = None
            self.initial_x = None
            self.initial_y = None

    def waitForCommand(self):
        self.q = self.robotState().getIpoJointPosition()
        self.robotCommand().setJointPosition(self.q.astype(np.float32))
        
        # Initialize initial Z position
        if self.initial_p_z is None:
             p_curr = self.fk_func(self.q)
             self.initial_p_z = float(p_curr[2])
             self.node.get_logger().info(f"Initial Z Position: {self.initial_p_z}")

    def command(self):
        if self.q is None:
             self.q = self.robotState().getIpoJointPosition()
        
        # Map states to absolute Z positions (in meters)
        # Tool frame: 'WPG_plus_ZED', TCP: 'TCP/zero_at_ground', base: 'world'
        z_targets = {
            "UP": 0.250,      # 250mm
            "NEUTRAL": 0.350,  # 350mm
            "DOWN": 0.450      # 450mm
        }
        
        # Get target Z position for current state
        target_z = z_targets.get(self.node.z_state, 0.350)  # Default to NEUTRAL
        
        # Get current end-effector position
        p_curr = self.fk_func(self.q)
        current_z = float(p_curr[2])
        
        # Store initial position (x, y, orientation) to keep constant
        if self.initial_p_z is None:
            self.initial_p_z = current_z
            self.initial_x = float(p_curr[0])
            self.initial_y = float(p_curr[1])
            self.node.get_logger().info(f"Initial position: x={self.initial_x:.4f}, y={self.initial_y:.4f}, z={self.initial_p_z:.4f}")
        
        # Calculate error (only in Z, keep x and y constant)
        error_z = target_z - current_z
        
        # Check if position is reached (within 2mm tolerance)
        position_tolerance = 0.002  # 2mm
        if abs(error_z) < position_tolerance:
            # Position reached - publish status
            if not hasattr(self, '_last_reached_state') or self._last_reached_state != self.node.z_state:
                msg = String()
                msg.data = self.node.z_state
                self.node.position_reached_pub.publish(msg)
                self._last_reached_state = self.node.z_state
                self.node.get_logger().info(f"Position reached for state: {self.node.z_state}")
        
        # Velocity Goal (P-Controller)
        # Only move in Z, keep x and y at initial position
        v_z = self.Kp * error_z
        
        # Limit velocity for safety
        v_max = 0.05  # 5cm/s
        v_z = max(min(v_z, v_max), -v_max)
        
        # Velocity goal: only Z movement, no rotation
        vg = np.zeros(6)
        vg[2] = v_z  # Z velocity
        
        # Solve IK
        dt = self.robotState().getSampleTime()
        self.q = self.ik(self.q, vg, dt)
        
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
        node.fri_running = False
        node.app.disconnect()
        fri_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()
        node.get_logger().info('Goodbye')
        return 0

if __name__ == '__main__':
    sys.exit(main() or 0)

