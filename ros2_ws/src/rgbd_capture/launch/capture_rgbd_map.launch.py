from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config"),
        DeclareLaunchArgument("output_dir"),
        DeclareLaunchArgument("scene_metadata"),
        DeclareLaunchArgument("mode", default_value="survey"),
        Node(package="rgbd_capture", executable="capture_rgbd_map", output="screen", arguments=[
            "--config", LaunchConfiguration("config"),
            "--output-dir", LaunchConfiguration("output_dir"),
            "--scene-metadata", LaunchConfiguration("scene_metadata"),
            "--mode", LaunchConfiguration("mode"),
        ]),
    ])
