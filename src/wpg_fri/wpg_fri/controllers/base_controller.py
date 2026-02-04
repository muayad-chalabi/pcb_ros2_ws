from abc import ABC, abstractmethod
import numpy as np

class BaseController(ABC):
    """
    Abstract base class for FRI controllers.
    """
    
    @abstractmethod
    def compute_command(self, current_pose, target_pose, current_q, dt, wrench=None):
        """
        Compute the joint velocity command.
        
        Args:
            current_pose (dict): Dictionary containing 'position' (np.array [x,y,z]) 
                                 and 'orientation' (scipy.spatial.transform.Rotation object).
            target_pose (dict): Dictionary containing 'position' (np.array [x,y,z])
                                and 'orientation' (scipy.spatial.transform.Rotation object).
            current_q (np.array): Current joint positions.
            dt (float): Time step.
            wrench (np.array, optional): External Cartesian wrench [Fx, Fy, Fz, Tx, Ty, Tz].
            
        Returns:
            np.array: Joint velocity command (vg) of size 7.
        """
        pass
