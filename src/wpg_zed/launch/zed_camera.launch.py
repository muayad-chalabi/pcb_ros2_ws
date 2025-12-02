"""
Launch file for ZED camera and YOLO detection nodes with RViz2 visualization
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # Get package directory
    pkg_dir = get_package_share_directory('wpg_zed')
    rviz_config_file = os.path.join(pkg_dir, 'config', 'zed_rviz.rviz')
    
    # Declare launch arguments
    yolo_model_path_arg = DeclareLaunchArgument(
        'yolo_model_path',
        default_value='/home/roboter/Schreibtisch/roboterkomponenten/ZED 2i/Python Tutorial/yoloe-11l-seg.pt',
        description='Path to YOLO model file'
    )
    
    visual_prompts_dir_arg = DeclareLaunchArgument(
        'visual_prompts_dir',
        default_value='visual_prompts',
        description='Directory containing visual prompts'
    )
    
    enable_detection_arg = DeclareLaunchArgument(
        'enable_detection',
        default_value='true',
        description='Enable YOLO object detection'
    )
    
    frame_rate_arg = DeclareLaunchArgument(
        'frame_rate',
        default_value='30',
        description='Camera frame rate in Hz'
    )
    
    confidence_threshold_arg = DeclareLaunchArgument(
        'confidence_threshold',
        default_value='0.5',
        description='YOLO detection confidence threshold'
    )
    
    enable_rviz_arg = DeclareLaunchArgument(
        'enable_rviz',
        default_value='true',
        description='Launch RViz2 for visualization'
    )
    
    # ZED Camera Node - use package and executable separately
    zed_camera_node = Node(
        package='wpg_zed',
        executable='zed_camera_node',  # This looks in bin/ by default
        name='zed_camera_node',
        output='screen',
        parameters=[{
            'frame_rate': LaunchConfiguration('frame_rate'),
            'depth_mode': 'NEURAL_PLUS',
            'depth_min_distance': 0.2,
            'coordinate_units': 'METER'
        }]
    )
    
    # YOLO Detection Node (conditional)
    yolo_detection_group = GroupAction(
        condition=IfCondition(LaunchConfiguration('enable_detection')),
        actions=[
            Node(
                package='wpg_zed',
                executable='yolo_detection_node',  # This looks in bin/ by default
                name='yolo_detection_node',
                output='screen',
                parameters=[{
                    'model_path': LaunchConfiguration('yolo_model_path'),
                    'visual_prompts_dir': LaunchConfiguration('visual_prompts_dir'),
                    'confidence_threshold': LaunchConfiguration('confidence_threshold')
                }]
            )
        ]
    )
    
    # RViz2 Node (conditional)
    rviz_group = GroupAction(
        condition=IfCondition(LaunchConfiguration('enable_rviz')),
        actions=[
            Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                arguments=['-d', rviz_config_file],
                output='screen'
            )
        ]
    )
    
    return LaunchDescription([
        yolo_model_path_arg,
        visual_prompts_dir_arg,
        enable_detection_arg,
        frame_rate_arg,
        confidence_threshold_arg,
        enable_rviz_arg,
        zed_camera_node,
        yolo_detection_group,
        rviz_group
    ])
