#!/usr/bin/env python3
"""SIMULATION ONLY: turn Gazebo's perfect NavSat/IMU into what a dual ZED-F9P and an IMU would report.

RTK fixed in the open, RTK float under tree canopy (larger, slowly wandering error) [A].
Heading comes from the dual-antenna baseline; yaw is not taken from the IMU's perfect value.
On the real robot the GNSS driver publishes /gnss/fix and /gnss/heading instead.
"""
import math

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix


def rpy(q):
    r = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x**2 + q.y**2))
    p = math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x))))
    return r, p, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r/2), math.sin(r/2), math.cos(p/2), math.sin(p/2), math.cos(y/2), math.sin(y/2)
    return dict(w=cr*cp*cy + sr*sp*sy, x=sr*cp*cy - cr*sp*sy, y=cr*sp*cy + sr*cp*sy, z=cr*cp*sy - sr*sp*cy)


class GnssSim(Node):
    def __init__(self):
        super().__init__('gnss_sim')
        self.rng = np.random.default_rng(self.declare_parameter('seed', 0).value)
        truth = yaml.safe_load(open(self.declare_parameter('truth_file', '').value))
        self.trees = np.array([[o['x'], o['y'], 9.0 * o['size'] + 0.6] for o in truth['objects'] if o['cls'] == 'tree'])
        self.wander, self.pos, self.yaw_err = np.zeros(3), None, 0.0
        self.fix = self.create_publisher(NavSatFix, '/gnss/fix', 10)
        self.head = self.create_publisher(Imu, '/gnss/heading', 10)
        self.imu = self.create_publisher(Imu, '/imu/data', 50)
        self.create_subscription(Odometry, '/ground_truth/odom', lambda m: setattr(self, 'pos', m.pose.pose), 10)
        self.create_subscription(NavSatFix, '/gnss/ideal', self.on_fix, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu/ideal', self.on_imu, qos_profile_sensor_data)

    def on_fix(self, m):
        if self.pos is None:
            return
        x, y = self.pos.position.x, self.pos.position.y
        canopy = bool((np.hypot(self.trees[:, 0] - x, self.trees[:, 1] - y) < self.trees[:, 2]).any())
        s = 0.40 if canopy else 0.015
        a = math.exp(-0.2 / 8.0)      # 5 Hz, 8 s correlation time
        self.wander = a * self.wander + math.sqrt(1 - a * a) * self.rng.normal(size=3) * s * 0.8
        if not canopy:
            self.wander = np.clip(self.wander, -0.03, 0.03)
        e = self.wander + self.rng.normal(size=3) * s * 0.6
        m.latitude += e[1] / 110650.0
        m.longitude += e[0] / (111320.0 * math.cos(math.radians(m.latitude)))
        m.altitude += 1.5 * e[2]
        m.status.status = 1 if canopy else 2        # SBAS-grade / GBAS (RTK fixed)
        v = s * s
        m.position_covariance = [v, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, 4 * v]
        m.position_covariance_type = 2
        m.header.frame_id = 'gnss_link'
        self.fix.publish(m)
        s = math.radians(3.0 if canopy else 0.7)    # 0.6 m baseline
        h = Imu()
        h.header.stamp, h.header.frame_id = m.header.stamp, 'base_link'
        yaw = rpy(self.pos.orientation)[2] + self.rng.normal() * s
        q = quat(0, 0, yaw)
        for k, val in q.items():
            setattr(h.orientation, k, val)
        h.orientation_covariance = [1e3, 0.0, 0.0, 0.0, 1e3, 0.0, 0.0, 0.0, s * s]
        self.head.publish(h)

    def on_imu(self, m):
        r, p, _ = rpy(m.orientation)
        q = quat(r + self.rng.normal() * 0.003, p + self.rng.normal() * 0.003, 0.0)
        for k, v in q.items():
            setattr(m.orientation, k, v)
        m.orientation_covariance = [1e-5, 0.0, 0.0, 0.0, 1e-5, 0.0, 0.0, 0.0, 1e6]
        m.angular_velocity_covariance = [4e-6, 0.0, 0.0, 0.0, 4e-6, 0.0, 0.0, 0.0, 4e-6]
        m.linear_acceleration_covariance = [4e-4, 0.0, 0.0, 0.0, 4e-4, 0.0, 0.0, 0.0, 4e-4]
        m.header.frame_id = 'imu_link'
        self.imu.publish(m)


rclpy.init()
try:
    rclpy.spin(GnssSim())
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
