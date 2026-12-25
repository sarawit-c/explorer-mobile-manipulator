"""Everything: Gazebo, localization, Nav2, recognition, MoveIt, RViz. Add mission:=true to start the mission too."""
import os

from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource as Py
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node

SIM = {'use_sim_time': True}


def generate_launch_description():
    inc = lambda pkg, f, **a: IncludeLaunchDescription(Py(f'{share(pkg)}/launch/{f}'), launch_arguments=a.items())
    py = os.path.join(os.environ.get('EXPLORER_WS', os.path.expanduser('~/explorer_ws')), '.venv/bin/python')
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='1', description='field site number'),
        DeclareLaunchArgument('noise_seed', default_value='0'), DeclareLaunchArgument('spawn', default_value='', description='x,y,yaw (tests only)'),
        DeclareLaunchArgument('gui', default_value='true'), DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('mission', default_value='false'), DeclareLaunchArgument('report', default_value=''),
        inc('explorer_gazebo', 'sim.launch.py', seed=LC('seed'), spawn=LC('spawn'), gui=LC('gui'), noise_seed=LC('noise_seed')),
        TimerAction(period=8.0, actions=[inc('explorer_navigation', 'navigation.launch.py'), inc('explorer_manipulation', 'moveit.launch.py')]),
        TimerAction(period=8.0, actions=[
            Node(package='explorer_perception', executable='object_detector.py', prefix=py, output='screen', parameters=[SIM]),
            Node(package='explorer_perception', executable='object_map.py', output='screen', parameters=[SIM])]),
        Node(package='rviz2', executable='rviz2', arguments=['-d', share('explorer_bringup') + '/rviz/explorer.rviz'], parameters=[SIM], condition=IfCondition(LC('rviz'))),
        Node(package='explorer_bringup', executable='mission.py', output='screen', parameters=[SIM, {'report': LC('report')}], condition=IfCondition(LC('mission'))),
    ])
