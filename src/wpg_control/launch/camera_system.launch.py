from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    """
    Launch file for camera-based robot control.
    This launches:
    - FRI node (robot control)
    - Camera state machine (converts plane detections to target poses)
    
    To use this system:
    1. Launch this file: ros2 launch wpg_control camera_system.launch.py
    2. Launch ZED camera: ros2 launch zed_display_rviz2 display_zed_cam.launch.py camera_model:=zed2i
    3. Click on a plane in RViz to send the robot to that location
    """
    
    fri_node = Node(
        package='wpg_fri',
        executable='fri_node',
        name='fri_node',
        output='screen',
        parameters=[
            {'lbr_ver': 'iiwa14'},
            {'port': 30200}
        ]
    )
    
    camera_state_machine_node = Node(
        package='wpg_control',
        executable='camera_state_machine',
        name='camera_state_machine',
        output='screen'
    )

    return LaunchDescription([
        fri_node,
        camera_state_machine_node
    ])
