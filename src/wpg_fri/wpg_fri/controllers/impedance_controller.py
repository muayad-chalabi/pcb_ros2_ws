import numpy as np
from scipy.spatial.transform import Rotation as R
from .base_controller import BaseController

class ImpedanceController(BaseController):
    def __init__(self, stiffness=100.0, damping=10.0, stiffness_angular=20.0, damping_angular=2.0, mass=1.0, v_max=0.05):
        """
        Simple Admittance Controller.
        
        Args:
            stiffness (float): Translational stiffness (Kp).
            damping (float): Translational damping (Kv).
            stiffness_angular (float): Rotational stiffness.
            damping_angular (float): Rotational damping.
            mass (float): Virtual mass (simplified gain factor).
            v_max (float): Maximum cartesian velocity.
        """
        self.K_p_lin = stiffness
        self.K_d_lin = damping
        self.K_p_ang = stiffness_angular
        self.K_d_ang = damping_angular
        
        # Admittance gains (inverse of impedance)
        # Simplified: v_compliant = F / damping  (ignoring mass dynamics for stable quasi-static behavior)
        # Or typically: M*a + D*v + K*x = F
        # For velocity interaction: v_ref = v_nominal + (F / D)
        self.adm_lin = 0.001 # m/s per N
        self.adm_ang = 0.001 # rad/s per Nm
        
        self.v_max = v_max
        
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
        target_r = target_pose['orientation']
        
        # 1. Clamping Target Position
        target_x = max(min(target_p[0], self.cartesian_limits["x_max"]), self.cartesian_limits["x_min"])
        target_y = max(min(target_p[1], self.cartesian_limits["y_max"]), self.cartesian_limits["y_min"])
        target_z = max(min(target_p[2], self.cartesian_limits["z_max"]), self.cartesian_limits["z_min"])
        
        # 2. Nominal P-Control (Spring)
        error_x = target_x - current_p[0]
        error_y = target_y - current_p[1]
        error_z = target_z - current_p[2]
        
        # Orientation Error
        error_rotation = target_r * current_r.inv()
        rot_vec = error_rotation.as_rotvec()
        
        # Base Command (Virtual Spring Force / Damping -> Velocity)
        # v_nominal = (K * error) / D
        # Or standard P-control: Kp * error
        
        # Let's treat stiffness as the Kp for position error
        # Effectively: F_spring = K * error. v_cmd = F_spring * admittance?
        # Let's keep it simple: Standard P-control + Force Injection
        
        v_nominal_lin = np.array([
            error_x, error_y, error_z
        ]) * (self.K_p_lin / self.K_d_lin) # Very simplified: K/D ~ Time constant
        
        v_nominal_ang = np.array([
            rot_vec[0], rot_vec[1], rot_vec[2]
        ]) * (self.K_p_ang / self.K_d_ang)
        
        # 3. Force Interaction (Admittance)
        if wrench is not None:
             # Wrench: [Fx, Fy, Fz, Tx, Ty, Tz]
             # If external force pushes robot, robot should move WITH it (Compliance)
             # F_ext positive -> Robot moves positive?
             # Typically: M*x_dd + D*x_d + K*x = F_ext
             # If F_ext > 0 (pushing robot), and K*x=0, then D*x_d = F_ext => x_d = F_ext/D
             # Velocity is PROPORTIONAL to Force.
             
             # Need to ensure coordinates are consistent.
             # Wrench is usually in Base frame if calculated via Jacobian in Base frame.
             # fri_node calculates Wrench in Base frame (lbr_link_0).
             
             f_ext = wrench[:3]
             t_ext = wrench[3:]
             
             # Apply deadband to avoid drift from noise
             FORCE_DEADBAND = 2.0 # N
             TORQUE_DEADBAND = 0.5 # Nm
             
             f_ext = np.where(np.abs(f_ext) < FORCE_DEADBAND, 0.0, f_ext)
             t_ext = np.where(np.abs(t_ext) < TORQUE_DEADBAND, 0.0, t_ext)
             
             # Compliance: Move in direction of force
             v_compliance_lin = f_ext * self.adm_lin
             v_compliance_ang = t_ext * self.adm_ang
             
        else:
             v_compliance_lin = np.zeros(3)
             v_compliance_ang = np.zeros(3)
        
        # 4. Combine
        v_cmd_lin = v_nominal_lin + v_compliance_lin
        v_cmd_ang = v_nominal_ang + v_compliance_ang
        
        vg = np.concatenate([v_cmd_lin, v_cmd_ang])
        
        # 5. Velocity Clamping
        vg = np.clip(vg, -self.v_max, self.v_max)
        
        return vg
