#!/usr/bin/env python3
"""Split LiDAR and depth points into ground and obstacles on sloping ground.

A robot-centred 0.25 m grid keeps the ground height. A point is an obstacle when it stands more than
min_height above the local ground, or when the ground itself is steeper than max_slope_deg.
Output clouds are in the odom frame with z = height above ground, so Nav2 layers need no slope handling.
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from scipy.ndimage import grey_opening, minimum_filter, distance_transform_edt, gaussian_filter
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

LATEST = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)      # never work through a backlog
CELL, N = 0.25, 121      # 30 m x 30 m


def matrix(t):
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]), np.array([p.x, p.y, p.z])


def cloud(points, frame, stamp):
    m = PointCloud2(header=Header(frame_id=frame, stamp=stamp), height=1, width=len(points), point_step=12, row_step=12 * len(points), is_dense=True)
    m.fields = [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate('xyz')]
    m.data = np.asarray(points, np.float32).tobytes()
    return m


class Terrain(Node):
    def __init__(self):
        super().__init__('terrain_segmentation')
        g = lambda k, v: self.declare_parameter(k, v).value
        self.min_h, self.max_h, self.max_slope = g('min_height', 0.09), g('max_height', 1.6), math.tan(math.radians(g('max_slope_deg', 22.0)))
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        self.info = None
        self.depth_step = 6
        self.last_depth = None
        self.pub = {k: self.create_publisher(PointCloud2, f'/terrain/{k}', 5) for k in ('lidar_obstacles', 'lidar_ground', 'depth_obstacles', 'depth_ground')}
        self.create_subscription(PointCloud2, '/lidar/points', self.on_lidar, LATEST)
        self.create_subscription(Image, '/camera/depth', self.on_depth, LATEST)
        self.create_subscription(CameraInfo, '/camera/camera_info', lambda m: setattr(self, 'info', m), qos_profile_sensor_data)

    def lookup(self, target, src, stamp):
        return matrix(self.tf.lookup_transform(target, src, stamp, Duration(seconds=0.15)))

    def split(self, p, frame, stamp, name, rng):
        try:
            Rb, tb = self.lookup('base_link', frame, stamp)
            Ro, to = self.lookup('odom', 'base_link', stamp)
        except TransformException:
            return
        b = p @ Rb.T + tb
        # crop the robot itself, including the stowed or working arm
        own = (b[:, 0] > -0.60) & (b[:, 0] < 0.60) & (np.abs(b[:, 1]) < 0.48)
        o = b[~own] @ Ro.T
        d = np.hypot(o[:, 0], o[:, 1])
        k = (d < rng) & (o[:, 2] < 3.0)
        o, d = o[k], d[k]
        if len(o) < 100:
            return
        ij = np.floor(o[:, :2] / CELL).astype(int) + N // 2
        k = (ij >= 0).all(1) & (ij < N).all(1)
        o, ij, d = o[k], ij[k], d[k]
        low = np.full((N, N), np.inf)
        np.minimum.at(low, (ij[:, 0], ij[:, 1]), o[:, 2])
        c = N // 2
        # the robot stands on ground, tilted like the robot itself (level ground here would fake a step in front of it on a slope)
        e = (np.arange(-2, 3)) * CELL + CELL / 2
        nx, ny, nz = Ro[:, 2]
        low[c - 2:c + 3, c - 2:c + 3] = (-0.136 - nx * e[:, None] - ny * e[None, :]) / nz
        known = np.isfinite(low)
        idx = distance_transform_edt(~known, return_distances=False, return_indices=True)
        filled = low[idx[0], idx[1]]
        # morphological opening removes objects up to 1.5 m wide; what remains is terrain
        ground = grey_opening(filled, size=(7, 7))
        ground = np.minimum(filled, ground + 0.05 + 0.0)
        smooth = gaussian_filter(ground, 1.0)
        gx, gy = np.gradient(smooth, CELL)
        slope = np.hypot(gx, gy)
        u, v = o[:, 0] / CELL + N // 2 - 0.5, o[:, 1] / CELL + N // 2 - 0.5
        i0, j0 = np.clip(u.astype(int), 0, N - 2), np.clip(v.astype(int), 0, N - 2)
        fu, fv = np.clip(u - i0, 0, 1), np.clip(v - j0, 0, 1)
        zg = (smooth[i0, j0] * (1 - fu) * (1 - fv) + smooth[i0 + 1, j0] * fu * (1 - fv) + smooth[i0, j0 + 1] * (1 - fu) * fv + smooth[i0 + 1, j0 + 1] * fu * fv)
        h = o[:, 2] - zg
        # noise grows with range, and the ground model is less exact where the ground is steep (+3 cm at 11 deg)
        limit = self.min_h + 0.012 * d + 0.15 * np.minimum(slope[ij[:, 0], ij[:, 1]], 0.4)
        steep = (slope[ij[:, 0], ij[:, 1]] > self.max_slope) & (d < 6)
        obs = ((h > limit) & (h < self.max_h)) | (steep & (h < self.max_h))
        gnd = ~obs & (np.abs(h) < limit)
        out = lambda m, z: np.c_[o[m, :2] + to[:2], z]
        self.pub[f'{name}_obstacles'].publish(cloud(out(obs, np.clip(h[obs], 0.1, 1.5)), 'odom', stamp))
        self.pub[f'{name}_ground'].publish(cloud(out(gnd, np.zeros(gnd.sum())), 'odom', stamp))

    def on_lidar(self, m):
        n = m.width * m.height
        a = np.frombuffer(m.data, np.uint8).reshape(n, m.point_step)
        p = np.frombuffer(a[:, :12].tobytes(), np.float32).reshape(n, 3)
        p = p[np.isfinite(p).all(1)].astype(float)
        self.split(p, m.header.frame_id, m.header.stamp, 'lidar', 15.0)

    def on_depth(self, m):
        if self.info is None:
            return
        s, k = self.depth_step, self.info.k
        z = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)[::s, ::s]
        v, u = np.mgrid[0:m.height:s, 0:m.width:s]
        ok = np.isfinite(z) & (z > 0.3) & (z < 5.0)
        z = z[ok].astype(float)
        p = np.c_[(u[ok] - k[2]) * z / k[0], (v[ok] - k[5]) * z / k[4], z]
        self.split(p, 'camera_optical_frame', m.header.stamp, 'depth', 5.0)


rclpy.init()
try:
    ex = MultiThreadedExecutor(3)          # TF must keep arriving while a callback waits for it
    ex.add_node(Terrain())
    ex.spin()
except (KeyboardInterrupt, ExternalShutdownException):
    pass
