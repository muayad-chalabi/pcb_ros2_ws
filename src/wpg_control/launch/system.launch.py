from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    ip_arg = DeclareLaunchArgument(
        'ip',
        default_value='172.31.1.250',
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

    # Argument to enable/disable State Machine
    enable_sm_arg = DeclareLaunchArgument(
        'enable_sm',
        default_value='true',
        description='Enable State Machine (disables manual click-to-move)'
    )
    
    manhattan_arg = DeclareLaunchArgument(
        'manhattan',
        default_value='true',
        description='Enable Manhattan path sequencing (one axis at a time)'
    )
    
    controller_type_arg = DeclareLaunchArgument(
        'controller_type',
        default_value='p_controller',
        description='Type of controller to use (p_controller, impedance_controller)'
    )

    from launch.conditions import IfCondition
    from launch.substitutions import PythonExpression

    # Conditional launch of State Machine
    state_machine_node = Node(
        package='wpg_control',
        executable='state_machine',
        name='state_machine',
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_sm'))
    )
    
    fri_node = Node(
        package='wpg_fri',
        executable='fri_node',
        name='fri_node',
        output='screen',
        parameters=[
            {'lbr_ver': 'iiwa14'},
            {'port': 30200},
            # Always block manual control in FRI node because:
            # - In Auto mode, wpg_control State Machine controls it.
            # - In Manual mode, the new Manual State Machine controls it.
            {'block_manual_control': True},
            {'manhattan': LaunchConfiguration('manhattan')},
            {'controller_type': LaunchConfiguration('controller_type')}
        ]
    )

    from launch.conditions import UnlessCondition
    
    # Conditional launch of Manual State Machine (when enable_sm is FALSE)
    manual_sm_node = Node(
        package='wpg_fri',
        executable='manual_sm_node',
        name='manual_sm_node',
        output='screen',
        condition=UnlessCondition(LaunchConfiguration('enable_sm')),
        parameters=[
            {'early_drop_enabled': True},
            {'force_threshold_z': -20.0}
        ]
    )

    # Standalone Point Cloud Freezer node
    point_cloud_freezer_node = Node(
        package='wpg_fri',
        executable='point_cloud_freezer',
        name='point_cloud_freezer',
        output='screen'
    )

    return LaunchDescription([
        ip_arg,
        port_arg,
        enable_sm_arg,
        manhattan_arg,
        controller_type_arg,
        driver_launch,
        state_machine_node,
        manual_sm_node,
        fri_node,
        point_cloud_freezer_node
    ])
