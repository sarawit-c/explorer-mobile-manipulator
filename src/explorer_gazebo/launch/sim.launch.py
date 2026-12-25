"""Gazebo + robot + controllers + sensor bridge + simulated GNSS."""
import os

import yaml
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command


def setup(ctx):
    seed, gui = LC('seed').perform(ctx), LC('gui').perform(ctx) == 'true'
    g = share('explorer_gazebo')
    world = f'{g}/worlds/site_{seed}.sdf'
    if not os.path.exists(world):
        raise RuntimeError(f'{world} not found; run: python3 src/explorer_gazebo/scripts/generate_site.py --seed {seed} and rebuild')
    truth = f'{g}/config/site_{seed}_truth.yaml'
    h = yaml.safe_load(open(truth))['home']
    if LC('spawn').perform(ctx):                          # tests only: start somewhere else than home
        import numpy as np
        x, y, yaw = map(float, LC('spawn').perform(ctx).split(','))
        Z = np.load(f'{g}/worlds/meshes/site_{seed}_z.npy')
        h = dict(x=x, y=y, z=float(Z[int(round((y + 34) / .5)), int(round((x + 34) / .5))]) + 0.1, yaw=yaw)
    urdf = ParameterValue(Command(['xacro ', share('explorer_description'), '/urdf/explorer.urdf.xacro']), value_type=str)
    sim = {'use_sim_time': True}
    spawn = Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-world', 'field_site', '-topic', 'robot_description', '-name', 'explorer', '-x', str(h['x']), '-y', str(h['y']), '-z', str(h['z'] + 0.17), '-Y', str(h['yaw'])])
    ctl = Node(package='controller_manager', executable='spawner', output='screen',
               arguments=['joint_state_broadcaster', 'platform_velocity_controller', 'arm_controller', 'gripper_controller', '--controller-manager-timeout', '60', '--service-call-timeout', '60',
                          '--controller-ros-args', '-r /platform_velocity_controller/cmd_vel:=/cmd_vel -r /platform_velocity_controller/odom:=/wheel/odom'])
    args = ['gz', 'sim', '-r', world] if gui else ['gz', 'sim', '-r', '-s', '--headless-rendering', world]
    # the Gazebo camera follows the robot (sent a few times because the window opens at its own pace)
    track = ('track_mode: FOLLOW_LOOK_AT, follow_target: {name: "explorer"}, track_target: {name: "explorer"}, '
             'follow_offset: {x: -1.0, y: -3.0, z: 1.7}, track_offset: {x: 0.3, z: 0.4}, follow_pgain: 0.05, track_pgain: 0.05')
    follow = [ExecuteProcess(cmd=['bash', '-c', f"for i in 1 2 3 4; do sleep 5; gz topic -t /gui/track -m gz.msgs.CameraTrack -p '{track}'; done"], output='log')] if gui else []
    return follow + [
        ExecuteProcess(cmd=args, output='screen', on_exit=Shutdown()),
        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[{'robot_description': urdf}, sim]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[ctl])),
        Node(package='ros_gz_bridge', executable='parameter_bridge', parameters=[{'config_file': f'{g}/config/bridge.yaml'}, sim]),
        Node(package='explorer_gazebo', executable='gnss_sim.py', parameters=[{'truth_file': truth, 'seed': int(LC('noise_seed').perform(ctx))}, sim]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='1'), DeclareLaunchArgument('spawn', default_value='', description='x,y,yaw (tests only)'), DeclareLaunchArgument('noise_seed', default_value='0'), DeclareLaunchArgument('gui', default_value='true'),
        *[AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(share(p))) for p in ('explorer_gazebo', 'clearpath_platform_description', 'kortex_description', 'robotiq_description')],
        AppendEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', '/opt/ros/jazzy/lib'),
        OpaqueFunction(function=setup)])
