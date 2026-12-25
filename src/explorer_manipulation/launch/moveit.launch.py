from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    m = share('explorer_manipulation')
    c = (MoveItConfigsBuilder('explorer', package_name='explorer_manipulation')
         .robot_description(file_path=share('explorer_description') + '/urdf/explorer.urdf.xacro')
         .robot_description_semantic(file_path=f'{m}/config/explorer.srdf')
         .robot_description_kinematics(file_path=f'{m}/config/kinematics.yaml')
         .joint_limits(file_path=f'{m}/config/joint_limits.yaml')
         .trajectory_execution(file_path=f'{m}/config/moveit_controllers.yaml')
         .planning_pipelines(pipelines=['pilz_industrial_motion_planner', 'ompl'], default_planning_pipeline='pilz_industrial_motion_planner')
         .pilz_cartesian_limits(file_path=f'{m}/config/pilz_cartesian_limits.yaml').to_moveit_configs())
    return LaunchDescription([Node(package='moveit_ros_move_group', executable='move_group', output='screen', parameters=[
        c.to_dict(), {'use_sim_time': True, 'publish_robot_description_semantic': True, 'trajectory_execution.allowed_start_tolerance': 0.05,
                      'trajectory_execution.allowed_execution_duration_scaling': 3.0, 'trajectory_execution.allowed_goal_duration_margin': 5.0}])])
