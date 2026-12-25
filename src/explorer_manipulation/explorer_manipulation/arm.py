"""Blocking arm and gripper routines on top of MoveIt 2. The caller's node must be spinning in another thread."""
import math
import time

import numpy as np
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, MoveItErrorCodes, PlanningScene, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from rclpy.duration import Duration as RclDuration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint

ARM = [f'arm_joint_{i}' for i in range(1, 7)]
# stowed over the tray, tool down, reached by swinging round the right side (the mast is on the left)
STOW = [3.092, 0.27, -1.834, 0.0, -1.038, 1.5742]
FRONT = [0.0, 0.384, -1.527, 0.0, -1.231, 1.5742]        # tool down in front of the robot, 0.5 m above base_link
PICK_SEED = [0.0, 1.13, -1.19, 0.0, -0.82, 1.5708]
KNUCKLE, KNUCKLE_R = 'gripper_robotiq_85_left_knuckle_joint', 'gripper_robotiq_85_right_knuckle_joint'
FINGERS = {KNUCKLE: 1, 'gripper_robotiq_85_right_knuckle_joint': -1, 'gripper_robotiq_85_left_inner_knuckle_joint': 1,
           'gripper_robotiq_85_right_inner_knuckle_joint': -1, 'gripper_robotiq_85_left_finger_tip_joint': -1, 'gripper_robotiq_85_right_finger_tip_joint': 1}
TOUCH = ['gripper_robotiq_85_base_link'] + [f'gripper_robotiq_85_{a}_{b}_link' for a in ('left', 'right') for b in ('knuckle', 'finger', 'inner_knuckle', 'finger_tip')]
TRAY, TCP_CARRY, TCP_DROP = (-0.18, -0.02), 0.50, 0.365       # tcp heights in base_link for a 0.15 m container


class ArmError(RuntimeError):
    pass


class Arm:
    def __init__(self, node):
        self.n, self.js, self.grip_at = node, {}, None
        node.create_subscription(JointState, '/joint_states', lambda m: self.js.update(zip(m.name, m.position)), qos_profile_sensor_data)
        self.mg = ActionClient(node, MoveGroup, '/move_action')
        self.ex = ActionClient(node, ExecuteTrajectory, '/execute_trajectory')
        self.grip = ActionClient(node, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')
        self.ik = node.create_client(GetPositionIK, '/compute_ik')
        self.cart = node.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.scene = node.create_client(ApplyPlanningScene, '/apply_planning_scene')

    def ready(self, timeout=60.0):
        t = time.time()
        while time.time() - t < timeout:
            if self.mg.server_is_ready() and self.grip.server_is_ready() and self.ik.service_is_ready() and self.cart.service_is_ready() and KNUCKLE in self.js:
                return True
            time.sleep(0.2)
        return False

    # -- plumbing
    @staticmethod
    def wait(f, timeout, what):
        t = time.time()
        while not f.done():
            if time.time() - t > timeout:
                raise ArmError(f'{what}: timeout')
            time.sleep(0.01)
        return f.result()

    def act(self, client, goal, what, timeout=90.0):
        h = self.wait(client.send_goal_async(goal), 10.0, what)
        if not h.accepted:
            raise ArmError(f'{what}: rejected')
        return self.wait(h.get_result_async(), timeout, what).result

    def check(self, code, what):
        if code.val != MoveItErrorCodes.SUCCESS:
            raise ArmError(f'{what}: MoveIt error {code.val}')

    # -- motions
    def joints(self, q, what, speed=0.5):
        """Straight joint-space move (Pilz PTP): predictable, keeps the tool pointing down; MoveIt still checks collisions."""
        g = MoveGroup.Goal()
        r = g.request
        r.group_name, r.num_planning_attempts, r.allowed_planning_time = 'arm', 1, 4.0
        r.pipeline_id, r.planner_id = 'pilz_industrial_motion_planner', 'PTP'
        r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = speed
        r.start_state.is_diff = True
        r.goal_constraints = [Constraints(joint_constraints=[JointConstraint(joint_name=n, position=float(v), tolerance_above=0.005, tolerance_below=0.005, weight=1.0) for n, v in zip(ARM, q)])]
        g.planning_options.planning_scene_diff.is_diff = True
        g.planning_options.planning_scene_diff.robot_state.is_diff = True
        g.planning_options.replan, g.planning_options.replan_attempts = True, 3
        self.check(self.act(self.mg, g, what).error_code, what)

    def down_pose(self, x, y, z):
        """Gripper pointing straight down (base frame), turned with the arm so joint 6 stays put."""
        a = math.atan2(y, x - 0.20)
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        # Rz(a) * Rx(pi)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = math.cos(a / 2), math.sin(a / 2), 0.0, 0.0
        return p

    def solve(self, pose, seed, what):
        r = GetPositionIK.Request()
        q = r.ik_request
        q.group_name, q.avoid_collisions, q.ik_link_name = 'arm', True, 'tcp_link'
        q.robot_state = RobotState(joint_state=JointState(name=ARM, position=[float(v) for v in seed]), is_diff=True)
        q.pose_stamped = PoseStamped(pose=pose)
        q.pose_stamped.header.frame_id = 'base_link'
        q.timeout = Duration(nanosec=300_000_000)
        a = self.wait(self.ik.call_async(r), 10.0, what)
        self.check(a.error_code, f'{what} (IK)')
        s = dict(zip(a.solution.joint_state.name, a.solution.joint_state.position))
        return [seed[i] + math.remainder(s[n] - seed[i], 2 * math.pi) if i in (0, 3, 5) else s[n] for i, n in enumerate(ARM)]

    def line(self, pose, what, speed=0.25):
        r = GetCartesianPath.Request()
        r.header.frame_id, r.group_name, r.link_name = 'base_link', 'arm', 'tcp_link'
        r.start_state.is_diff = True
        r.waypoints, r.max_step, r.jump_threshold, r.avoid_collisions = [pose], 0.01, 0.0, True
        r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = speed
        a = self.wait(self.cart.call_async(r), 10.0, what)
        if a.fraction < 0.98:
            raise ArmError(f'{what}: only {a.fraction*100:.0f}% of the straight path is feasible')
        self.check(self.act(self.ex, ExecuteTrajectory.Goal(trajectory=a.solution), what).error_code, what)

    @staticmethod
    def finger_goal(left, right, t_left, t_right=None):
        """Both fingers to their own angle; the right one may arrive earlier."""
        t_right = t_right or t_left
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = list(FINGERS)
        for t in sorted({t_left, t_right}):
            r, q = right * min(1.0, t / t_right), left * min(1.0, t / t_left)
            g.trajectory.points.append(JointTrajectoryPoint(positions=[float(s * (r if '_right_' in n else q)) for n, s in FINGERS.items()], time_from_start=Duration(sec=int(t), nanosec=int(t % 1 * 1e9))))
        return g

    def pause(self, seconds):
        self.n.get_clock().sleep_for(RclDuration(seconds=seconds))

    def gripper(self, angle, seconds=1.2):
        """0.0 = open (85 mm), 0.8 = closed."""
        self.grip_at = None
        self.act(self.grip, self.finger_goal(angle, angle, seconds), 'gripper')
        self.pause(0.4)

    def grasp(self, width=0.060, limit=0.65, squeeze=0.05):
        """Close on an object of known width; returns the pressing finger's angle at contact, or None for a miss.

        The 2F-85's linkage keeps both fingers in step, two free simulated fingers would push each other around.
        So the right finger waits where the object's side belongs (anvil) and the left one closes until it stalls."""
        anvil = max(0.0, 0.8 * (1 - width / 0.085)) + 0.02
        self.grip_at = None
        t_close, t_anvil = 4.0, 1.2
        h = self.wait(self.grip.send_goal_async(self.finger_goal(limit, anvil, t_close, t_anvil)), 10.0, 'grasp')
        h.get_result_async()
        clock = self.n.get_clock()
        t0, track = clock.now().nanoseconds * 1e-9, []
        while True:
            self.pause(0.02)
            t = clock.now().nanoseconds * 1e-9 - t0
            k = self.js[KNUCKLE]
            track = [q for q in track if t - q[0] < 0.4] + [(t, k)]
            # stalled: told to move on, but not moving for 0.4 s (free fingers cover about 0.06 rad in that time)
            # touching before the known width fits means the object is still off centre: push harder so it slides to the anvil
            lag = 0.06 if k > anvil - 0.04 else 0.25
            if t > t_anvil + 0.4 and limit * min(1.0, t / t_close) - k > lag and k - track[0][1] < 0.01 and t - track[0][0] > 0.3:
                break
            if t > t_close + 0.6:
                return None
        self.act(self.grip, self.finger_goal(k + squeeze, anvil, 0.1), 'hold')
        self.pause(0.6)
        self.grip_at = k + squeeze
        return k if self.holding() else None

    def fingers(self):
        return self.js[KNUCKLE], -self.js[KNUCKLE_R]

    def ground(self, z):
        """Keep the arm above the ground in front of the robot."""
        o = CollisionObject(id='ground', operation=CollisionObject.ADD)
        o.header.frame_id = 'base_link'
        p = Pose()
        p.position.x, p.position.z, p.orientation.w = 1.15, z - 0.05, 1.0
        o.primitives, o.primitive_poses = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[1.2, 2.4, 0.1])], [p]
        s = PlanningScene(is_diff=True)
        s.robot_state.is_diff = True
        s.world.collision_objects = [o]
        self.wait(self.scene.call_async(ApplyPlanningScene.Request(scene=s)), 10.0, 'scene')

    def attach(self, held):
        """Tell MoveIt whether a container (0.15 m tall, middle 0.02 m below the tcp) is in the hand."""
        o = CollisionObject(id='sample', operation=CollisionObject.ADD if held else CollisionObject.REMOVE)
        o.header.frame_id = 'tcp_link'
        if held:
            p = Pose()
            p.position.z, p.orientation.w = 0.02, 1.0
            o.primitives, o.primitive_poses = [SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[0.15, 0.031])], [p]
        s = PlanningScene(is_diff=True)
        s.robot_state.is_diff = True
        s.robot_state.attached_collision_objects = [AttachedCollisionObject(link_name='tcp_link', object=o, touch_links=TOUCH)]
        if not held:                                              # detaching drops it into the world: remove it there too
            s.world.collision_objects = [CollisionObject(id='sample', operation=CollisionObject.REMOVE)]
        self.wait(self.scene.call_async(ApplyPlanningScene.Request(scene=s)), 10.0, 'scene')

    # -- routines
    def stow(self):
        if abs(self.js['arm_joint_1']) < 1.5:                     # come up in front first, then swing round
            self.joints(FRONT, 'front')
        self.joints(STOW, 'stow')

    def holding(self):
        """Something between the fingers still keeps the pressing finger from reaching its commanded angle."""
        return self.grip_at is not None and self.grip_at - self.js[KNUCKLE] > 0.012

    def pick(self, x, y, z, say=print):
        """Pick an upright container whose axis passes (x, y) and whose middle is at height z (base_link). True when held."""
        self.ground(z - 0.095)
        self.gripper(0.0)
        grasp_z = z + 0.02
        above = self.down_pose(x, y, grasp_z + 0.17)
        say('moving above the object')
        self.joints(FRONT, 'front')
        self.joints(self.solve(above, PICK_SEED, 'pre-grasp'), 'pre-grasp')
        say('descending')
        self.line(self.down_pose(x, y, grasp_z), 'descend')
        k = self.grasp()
        say('fingers met nothing' if k is None else f'contact at finger angle {k:.3f}')
        self.line(above, 'lift')
        self.pause(0.5)
        if not self.holding():
            self.gripper(0.0)
            self.stow()
            return False
        return True

    def store(self, say=print):
        """Put the held container into the tray, then stow. False when it was lost on the way."""
        say('moving to the tray')
        self.attach(True)
        self.joints(FRONT, 'front', 0.3)
        self.joints(self.solve(self.down_pose(*TRAY, TCP_CARRY), STOW, 'above tray'), 'above tray', 0.3)
        if not self.holding():
            self.attach(False)
            self.gripper(0.0)
            self.stow()
            return False
        self.line(self.down_pose(*TRAY, TCP_DROP), 'lower into tray')
        self.gripper(0.0)
        self.attach(False)
        self.line(self.down_pose(*TRAY, TCP_CARRY), 'leave tray')
        self.stow()
        return True
