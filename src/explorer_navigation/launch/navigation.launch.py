"""Localization (dual EKF + navsat), terrain segmentation, live map and Nav2."""
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node

SIM = {'use_sim_time': True}


def generate_launch_description():
    d = share('explorer_navigation')
    ekf, nav = f'{d}/config/ekf.yaml', f'{d}/config/nav2.yaml'
    bt = {'default_nav_to_pose_bt_xml': f'{d}/behavior_trees/explore_nav.xml'}
    n = lambda pkg, exe, remap=(), extra=(): Node(package=pkg, executable=exe, name=exe, output='screen', parameters=[nav, SIM, *extra], remappings=list(remap))
    raw = [('cmd_vel', 'cmd_vel_nav')]
    lifecycle = ['controller_server', 'planner_server', 'behavior_server', 'velocity_smoother', 'collision_monitor', 'bt_navigator']
    return LaunchDescription([
        Node(package='robot_localization', executable='ekf_node', name='ekf_odom', parameters=[ekf, SIM], remappings=[('odometry/filtered', '/odometry/local')]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_map', parameters=[ekf, SIM], remappings=[('odometry/filtered', '/odometry/global')]),
        Node(package='robot_localization', executable='navsat_transform_node', name='navsat_transform', parameters=[ekf, SIM],
             remappings=[('imu', '/gnss/heading'), ('gps/fix', '/gnss/fix'), ('odometry/filtered', '/odometry/global'), ('odometry/gps', '/gnss/odometry')]),
        Node(package='explorer_navigation', executable='terrain_segmentation.py', output='screen', parameters=[SIM]),
        Node(package='explorer_navigation', executable='site_mapper.py', output='screen', parameters=[SIM]),
        n('nav2_controller', 'controller_server', raw), n('nav2_planner', 'planner_server'), n('nav2_behaviors', 'behavior_server', raw),
        n('nav2_velocity_smoother', 'velocity_smoother', raw), n('nav2_collision_monitor', 'collision_monitor'), n('nav2_bt_navigator', 'bt_navigator', extra=[bt]),
        TimerAction(period=8.0, actions=[Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager', output='screen',
                                              parameters=[SIM, {'autostart': True, 'node_names': lifecycle, 'bond_timeout': 10.0}])]),
    ])
