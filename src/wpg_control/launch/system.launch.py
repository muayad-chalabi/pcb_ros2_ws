from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    ip_arg = DeclareLaunchArgument(
        'ip',
        default_value='127.0.0.1',
        description='IP address of the gripper'
    )
    
    port_arg = DeclareLaunchArgument(
        'port',
        default_value='10001',
        description='Port of the gripper'
    )

    driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('wpg_driver'),
                'launch',
                'driver.launch.py'
            ])
        ),
        launch_arguments={
            'ip': LaunchConfiguration('ip'),
            'port': LaunchConfiguration('port')
        }.items()
    )

    state_machine_node = Node(
        package='wpg_control',
        executable='state_machine',
        name='state_machine',
        output='screen'
    )
    
#    fri_node = Node(
#        package='wpg_fri',
#        executable='fri_node',
#        name='fri_node',
#        output='screen',
#        parameters=[
#            {'lbr_ver': 'iiwa14'},
#            {'hostname': ''},  # Empty = auto-discover
#            {'port': 30200}
#        ]
#    )

    return LaunchDescription([
        ip_arg,
        port_arg,
        driver_launch,
        state_machine_node,
        #fri_node
    ])
