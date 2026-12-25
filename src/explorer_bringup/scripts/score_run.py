#!/usr/bin/env python3
"""Independent referee: judges a run from simulator ground truth, not from the robot's own opinion.

  score_run.py --truth site_1_truth.yaml --out run.json      runs until /mission/state is DONE or FAILED
Checks: container inside the tray, true distance to home, tilt, localization error and body contact with props.
"""
import argparse
import json
import math

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

p = argparse.ArgumentParser()
p.add_argument('--truth', required=True)
p.add_argument('--out', required=True)
p.add_argument('--timeout', type=float, default=2400.0)
a = p.parse_args()
truth = yaml.safe_load(open(a.truth))
rclpy.init()
n = rclpy.create_node('score_run', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
s = dict(tilt=0.0, err=[], gt=None, obj=None, state='', close=9.0, close_to='')
props = np.array([[o['x'], o['y'], {'tree': o['size'], 'rock': 0.62 * o['size'], 'wooden_crate': 0.8 * o['size'], 'traffic_cone': 0.12}.get(o['cls'], 0.033)] for o in truth['objects'] if o['cls'] != 'sample_container'])
names = [o['name'] for o in truth['objects'] if o['cls'] != 'sample_container']


def rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def on_gt(m):
    q = m.pose.pose
    R, t = rot(q.orientation), np.array([q.position.x, q.position.y, q.position.z])
    s['gt'] = (R, t)
    s['tilt'] = max(s['tilt'], math.degrees(math.acos(min(1, R[2, 2]))))
    d = (props[:, :2] - t[:2]) @ np.array([[R[0, 0], -R[1, 0]], [R[1, 0], R[0, 0]]])
    gap = np.hypot(np.maximum(np.abs(d[:, 0]) - 0.495, 0), np.maximum(np.abs(d[:, 1]) - 0.349, 0)) - props[:, 2]
    if gap.min() < s['close']:
        s['close'], s['close_to'] = float(gap.min()), names[int(gap.argmin())]


def on_ekf(m):
    if s['gt'] is not None and s['state'] and not s['state'].startswith('INIT'):      # from mission start on
        s['err'].append(math.hypot(m.pose.pose.position.x - s['gt'][1][0], m.pose.pose.position.y - s['gt'][1][1]))


def on_obj(m):
    v = m.pose.pose.position
    s['obj'] = np.array([v.x, v.y, v.z])


n.create_subscription(Odometry, '/ground_truth/odom', on_gt, 10)
n.create_subscription(Odometry, '/odometry/global', on_ekf, 10)
n.create_subscription(Odometry, '/ground_truth/container', on_obj, 10)
n.create_subscription(String, '/mission/state', lambda m: s.__setitem__('state', m.data), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
end = None
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.5)
    t = n.get_clock().now().nanoseconds * 1e-9
    if s['state'].startswith(('DONE', 'FAILED')) or t > a.timeout:
        end = end or t
        if t - end > 1.5:
            break
R, t = s['gt']
o = R.T @ (s['obj'] - t) if s['obj'] is not None else np.full(3, np.nan)
in_tray = bool(abs(o[0] + 0.18) < 0.16 and abs(o[1]) < 0.18 and 0.2 < o[2] < 0.45)
home = math.hypot(t[0] - truth['home']['x'], t[1] - truth['home']['y'])
e = np.array(s['err'] or [np.nan])
r = dict(seed=truth['seed'], mission_said=s['state'], container_in_tray=in_tray, container_in_base=[round(float(v), 3) for v in o], home_error_true_m=round(home, 3),
         max_tilt_deg=round(s['tilt'], 1), closest_gap_m=round(s['close'], 3), closest_to=s['close_to'], loc_rms_m=round(float(np.sqrt((e**2).mean())), 3), loc_max_m=round(float(e.max()), 3))
r['success'] = bool(in_tray and home <= 0.5 and s['tilt'] < 30 and s['close'] > 0)
json.dump(r, open(a.out, 'w'), indent=1)
print(json.dumps(r))
