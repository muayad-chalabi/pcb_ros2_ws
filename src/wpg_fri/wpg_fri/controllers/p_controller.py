import numpy as np
from scipy.spatial.transform import Rotation as R
from .base_controller import BaseController

class PController(BaseController):
    def __init__(self, Kp=2.0, Kp_angular=0.5, v_max=0.05):
        self.Kp = Kp
        self.Kp_angular = Kp_angular
        self.v_max = v_max
        
        # Cartesian safety limits (in meters)
        self.cartesian_limits = {
            "x_min": -1.0, "x_max": 1.0,
            "y_min": -1.0, "y_max": 1.0,
            "z_min": 0.215, "z_max": 0.800
        }

    def compute_command(self, current_pose, target_pose, current_q, dt, wrench=None):
        # Extract current state
        current_p = current_pose['position']
        current_r = current_pose['orientation']
        
        # Extract target state
        target_p = target_pose['position']
        target_r = target_pose['orientation'] # This is expected to be a Rotation object
        
        # 1. Clamping Target Position
        target_x = max(min(target_p[0], self.cartesian_limits["x_max"]), self.cartesian_limits["x_min"])
        target_y = max(min(target_p[1], self.cartesian_limits["y_max"]), self.cartesian_limits["y_min"])
        target_z = max(min(target_p[2], self.cartesian_limits["z_max"]), self.cartesian_limits["z_min"])
        
        # 2. Position Error
        error_x = target_x - current_p[0]
        error_y = target_y - current_p[1]
        error_z = target_z - current_p[2]
        
        # 3. Orientation Error
        # Calculate rotation from current to target
        # errorR * R_curr = R_target  => errorR = R_target * inv(R_curr)
        # Note: In fri_node it was: error_rotation = self.initial_rotation * current_rotation.inv()
        # Here target_r plays the role of initial_rotation (or whatever target is passed)
        error_rotation = target_r * current_r.inv()
        rot_vec = error_rotation.as_rotvec()
        
        # 4. Control Law
        vg = np.array([
            self.Kp * error_x,
            self.Kp * error_y,
            self.Kp * error_z,
            self.Kp_angular * rot_vec[0],
            self.Kp_angular * rot_vec[1],
            self.Kp_angular * rot_vec[2]
        ])
        
        # 5. Velocity Clamping
        vg = np.clip(vg, -self.v_max, self.v_max)
        
        return vg
