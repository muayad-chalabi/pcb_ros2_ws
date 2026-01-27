import socket
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from wpg_msgs.action import Grip, Release, Move
from wpg_msgs.action import Home as HomeAction
from wpg_msgs.srv import Home as HomeService
from wpg_msgs.srv import GetStatus
from std_msgs.msg import Float32

class WPGDriver(Node):
    def __init__(self):
        super().__init__('wpg_driver')
        
        self.declare_parameter('ip', '172.31.1.250')
        self.declare_parameter('port', 10001)
        
        self.ip = self.get_parameter('ip').value
        self.port = self.get_parameter('port').value
        
        self.sock = None
        self.connected = False
        
        self.connect()
        
        # Publishers
        self.width_pub = self.create_publisher(Float32, '/wpg/width', 10)
        
        # Action Servers
        self._action_grip = ActionServer(
            self, Grip, 'wpg/grip', self.execute_grip_callback)
        self._action_release = ActionServer(
            self, Release, 'wpg/release', self.execute_release_callback)
        self._action_move = ActionServer(
            self, Move, 'wpg/move', self.execute_move_callback)
        self._action_home = ActionServer(
            self, HomeAction, 'wpg/home', self.execute_home_callback)
            
        # Service Servers
        self.srv_home = self.create_service(HomeService, 'wpg/home', self.home_callback)
        self.srv_status = self.create_service(GetStatus, 'wpg/get_status', self.get_status_callback)
        
        # Timer for status/position polling (10Hz)
        self.poll_timer = self.create_timer(0.1, self.poll_status)
        
        self.get_logger().info(f'WPG Driver started on {self.ip}:{self.port}')

    def poll_status(self):
        if not self.connected:
            return
            
        try:
            # Polling position
            pos_resp = self.send_command("VALUE[0][0]?")
            if "VALUE" in pos_resp:
                width_mm = float(pos_resp.split('=')[1]) / 1000.0
                msg = Float32()
                msg.data = width_mm
                self.width_pub.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Error in poll_status: {e}")

    def connect(self):
        try:
            if self.sock:
                self.sock.close()
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(2.0)
            self.sock.connect((self.ip, self.port))
            self.connected = True
            self.get_logger().info('Connected to gripper')
        except Exception as e:
            self.get_logger().error(f'Failed to connect: {e}')
            self.connected = False

    def send_command(self, cmd):
        if not self.connected:
            self.connect()
            if not self.connected:
                return "ERR: Not connected"
        
        try:
            self.get_logger().debug(f'Sending: {cmd}')
            self.sock.send(str.encode(cmd + "\r\n"))
            data = self.sock.recv(1024)
            response = data.decode().strip()
            self.get_logger().debug(f'Received: {response}')
            
            if "ERR" in response:
                if "ERR 21" in response:
                    self.get_logger().debug(f'Gripper busy/ignored (ERR 21): {response}')
                else:
                    self.get_logger().warn(f'Gripper Error: {response}')
                # Attempt recovery if needed, similar to original script
                # self.sock.send(b"DISABLE(0)\r\n")
                # self.sock.send(b"ENABLE(0)\r\n")
            
            return response
        except Exception as e:
            self.get_logger().error(f'Socket exception: {e}')
            self.connected = False
            return f"ERR: {e}"

    def execute_grip_callback(self, goal_handle):
        self.get_logger().info('Executing Grip...')
        goal = goal_handle.request
        
        # Default values if 0
        width = goal.width if goal.width > 0 else 118.0
        force = goal.force if goal.force > 0 else 50.0
        speed = goal.speed if goal.speed > 0 else 50.0
        
        # Convert to gripper units (mm * 1000, etc)
        # GRIPCFG[0][0]=["tube", item_depth, opening_wide, force, grip_vel, 0, release_vel, 0, 0]
        # Mapping based on original script:
        # item_depth (p2 in old script) -> I don't have this in my message, assume default or derive?
        # The original script had: item_depth, opening_wide, force, grip_vel, release_vel
        # My Grip message has: width, force, speed.
        # Let's assume 'width' is the item size we are gripping? Or the opening width?
        # Original script: "item_depth" (3.41 default), "opening_wide" (118 default).
        # When gripping, we usually care about the force and speed.
        # Let's use sensible defaults for the configuration string to match the original script's logic.
        
        item_depth_str = "3410" # 3.41 * 1000
        opening_wide_str = "118000" # 118.0 * 1000
        force_str = str(int(force / 300.0 * 100 * 1000)) # Scaled as per original script
        grip_vel_str = str(int(speed * 1000))
        release_vel_str = "50000" # Default release speed
        
        cfg_cmd = f'GRIPCFG[0][0]=["tube",{item_depth_str},{opening_wide_str},{force_str},{grip_vel_str},0,{release_vel_str},0,0]'
        self.send_command(cfg_cmd)
        
        resp = self.send_command("GRIP(0,0)")
        
        result = Grip.Result()
        if "ERR" in resp:
            result.success = False
            result.message = resp
            goal_handle.abort()
        else:
            result.success = True
            result.message = resp
            goal_handle.succeed()
            
        return result

    def execute_release_callback(self, goal_handle):
        self.get_logger().info('Executing Release...')
        goal = goal_handle.request
        
        width = goal.width if goal.width > 0 else 118.0
        speed = goal.speed if goal.speed > 0 else 50.0
        
        # Configure for release
        # We need to set the opening width
        opening_wide_str = str(int(width * 1000))
        release_vel_str = str(int(speed * 1000))
        
        # We reuse the last config or send a new one. 
        # To be safe, let's send a config.
        # We need to fill other values too.
        item_depth_str = "3410"
        force_str = "10000" # Default force
        grip_vel_str = "50000"
        
        cfg_cmd = f'GRIPCFG[0][0]=["tube",{item_depth_str},{opening_wide_str},{force_str},{grip_vel_str},0,{release_vel_str},0,0]'
        self.send_command(cfg_cmd)
        
        resp = self.send_command("RELEASE(0,0)")
        
        result = Release.Result()
        if "ERR" in resp:
            result.success = False
            result.message = resp
            goal_handle.abort()
        else:
            result.success = True
            result.message = resp
            goal_handle.succeed()
        return result

    def execute_move_callback(self, goal_handle):
        self.get_logger().info('Executing Move...')
        goal = goal_handle.request
        
        width = goal.width
        # Check limits
        if not (34.1 <= width <= 118.0):
             result = Move.Result()
             result.success = False
             result.message = "Width out of range (34.1 - 118.0)"
             goal_handle.abort()
             return result

        val = int(width * 1000)
        resp = self.send_command(f"SETVAL(0, 0, {val})")
        
        result = Move.Result()
        if "ERR" in resp:
            result.success = False
            result.message = resp
            goal_handle.abort()
        else:
            result.success = True
            result.message = resp
            goal_handle.succeed()
        return result

    def execute_home_callback(self, goal_handle):
        self.get_logger().info('Executing Home Action...')
        # goal = goal_handle.request # No args needed
        
        resp = self.send_command("HOME(0)")
        
        result = HomeAction.Result()
        if "ERR" in resp:
            result.success = False
            result.message = resp
            goal_handle.abort()
        else:
            result.success = True
            result.message = resp
            goal_handle.succeed()
        return result

    def home_callback(self, request, response):
        self.get_logger().info('Homing...')
        resp = self.send_command("HOME(0)")
        if "ERR" in resp:
            response.success = False
            response.message = resp
        else:
            response.success = True
            response.message = resp
        return response

    def get_status_callback(self, request, response):
        # Read values
        # 0: Pos, 1: Speed, 2: Force
        pos_resp = self.send_command("VALUE[0][0]?")
        speed_resp = self.send_command("VALUE[0][1]?")
        force_resp = self.send_command("VALUE[0][2]?")
        state_resp = self.send_command("DEVSTATE[0]")
        
        # Parse responses (format: "VALUE[0][0]=<val>")
        try:
            if "VALUE" in pos_resp:
                response.position = float(pos_resp.split('=')[1]) / 1000.0
            if "VALUE" in speed_resp:
                response.speed = float(speed_resp.split('=')[1]) / 1000.0
            if "VALUE" in force_resp:
                response.force = float(force_resp.split('=')[1]) / 1000.0 
            
            # Parse state (format: "DEVSTATE[0]=<val>")
            dev_state = "UNKNOWN"
            if "DEVSTATE" in state_resp:
                dev_state = state_resp.split('=')[1]
            
            response.status = f"OK; State: {dev_state}"
        except Exception as e:
            response.status = f"Parse Error: {e}"
            
        return response

def main(args=None):
    rclpy.init(args=args)
    driver = WPGDriver()
    rclpy.spin(driver)
    driver.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
