import os
import optas


def load_robot(lbr_med_num, time_derivs):
    # Get the directory of this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Handle iiwa14 explicitly, otherwise assume med number
    if str(lbr_med_num) == "iiwa14":
        xacro_file_name = os.path.join(current_dir, "robots/iiwa14.urdf.xacro")
    else:
        xacro_file_name = os.path.join(current_dir, f"robots/med{lbr_med_num}.urdf.xacro")
    
    robot = optas.RobotModel(xacro_filename=xacro_file_name, time_derivs=time_derivs)
    return robot
