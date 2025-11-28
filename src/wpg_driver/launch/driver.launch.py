from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'ip',
            default_value='172.31.1.250',
            description='IP address of the gripper'
        ),
        DeclareLaunchArgument(
            'port',
            default_value='10001',
            description='Port of the gripper'
        ),
        Node(
            package='wpg_driver',
            executable='driver',
            name='wpg_driver',
            output='screen',
            parameters=[{
                'ip': LaunchConfiguration('ip'),
                'port': LaunchConfiguration('port')
            }]
        )
    ])
