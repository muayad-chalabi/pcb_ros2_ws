#!/usr/bin/env python3
"""
Standalone FRI client that subscribes to ROS2 topics.
Matches the structure of task_teleop.py from pyFRI examples.
"""
import argparse
import sys
import threading
import pyfri as fri
import numpy as np

# ROS2 imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class ROSInterface(Node):
    """Minimal ROS2 node that just receives state commands"""
    def __init__(self):
        super().__init__('fri_ros_interface', allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        self.z_state = "NEUTRAL"
        self.subscription = self.create_subscription(
            String,
            '/wpg/z_state',
            self.z_state_callback,
            10)

    def z_state_callback(self, msg):
        self.z_state = msg.data


class FRIClient(fri.LBRClient):
    """Simple FRI Client that just echoes positions for now"""
    def __init__(self, ros_interface):
        super().__init__()
        self.ros = ros_interface
        self.q = None

    def monitor(self):
        pass

    def onStateChange(self, old_state, new_state):
        print(f"[FRI] State changed: {old_state} -> {new_state}")

    def waitForCommand(self):
        self.q = self.robotState().getIpoJointPosition()
        self.robotCommand().setJointPosition(self.q.astype(np.float32))

    def command(self):
        # Simple echo - just send back current position
        self.q = self.robotState().getIpoJointPosition()
        self.robotCommand().setJointPosition(self.q.astype(np.float32))


def ros_spin_thread(ros_interface):
    """Run ROS2 spinning in background thread"""
    rclpy.spin(ros_interface)


def args_factory():
    parser = argparse.ArgumentParser(description='FRI Client with ROS2 integration')
    parser.add_argument('--hostname', type=str, default=None,
                        help='Robot IP address')
    parser.add_argument('--port', type=int, default=30200,
                        help='FRI port')
    parser.add_argument('--lbr_ver', type=str, default='iiwa14',
                        help='LBR version (e.g., 14, iiwa14)')
    return parser.parse_args()


def main():
    print("Running FRI Version:", fri.FRI_CLIENT_VERSION)
    
    args = args_factory()
    
    # Initialize ROS2
    rclpy.init()
    ros_interface = ROSInterface()
    
    # Start ROS2 in background thread
    ros_thread = threading.Thread(target=ros_spin_thread, args=(ros_interface,), daemon=True)
    ros_thread.start()
    
    # Initialize FRI client (without IK for now)
    client = FRIClient(ros_interface)
    app = fri.ClientApplication(client)
    
    # Connect to robot
    success = app.connect(args.port, args.hostname)
    
    if not success:
        print("Connection to KUKA Sunrise controller failed.")
        rclpy.shutdown()
        return 1
    
    print("Connection to KUKA Sunrise controller established.")
    
    try:
        while success:
            success = app.step()
            
            if client.robotState().getSessionState() == fri.ESessionState.IDLE:
                break
                
    except KeyboardInterrupt:
        pass
    except SystemExit:
        pass
    finally:
        app.disconnect()
        rclpy.shutdown()
        print("Goodbye")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

