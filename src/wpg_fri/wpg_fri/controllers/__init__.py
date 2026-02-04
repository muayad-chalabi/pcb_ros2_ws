from .p_controller import PController
from .impedance_controller import ImpedanceController

def create_controller(type_name, **kwargs):
    """
    Factory function to create a controller instance.
    
    Args:
        type_name (str): Name of the controller type ('p_controller', 'impedance_controller').
        **kwargs: Arguments to pass to the controller constructor.
        
    Returns:
        BaseController: Instance of the requested controller.
    """
    if type_name == 'p_controller':
        return PController(
            Kp=kwargs.get('Kp', 2.0),
            Kp_angular=kwargs.get('Kp_angular', 0.5)
        )
    elif type_name == 'impedance_controller':
        return ImpedanceController(
            stiffness=kwargs.get('stiffness', 100.0),
            damping=kwargs.get('damping', 10.0),
            stiffness_angular=kwargs.get('stiffness_angular', 20.0),
            damping_angular=kwargs.get('damping_angular', 2.0)
        )
    else:
        raise ValueError(f"Unknown controller type: {type_name}")
