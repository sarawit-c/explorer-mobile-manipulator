#!/usr/bin/env python3
"""Build the site map while driving: occupancy (LiDAR + depth) and what the camera has already inspected.

Poses come from the GNSS-fused EKF, so this is mapping with known poses, no loop closure needed.
/map       OccupancyGrid for Nav2: -1 unknown, 0 free, 100 occupied
/seen_map  OccupancyGrid: 100 where the camera had a clear view close enough to recognise a small object
"""
import math

import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener

RES = 0.10


class Mapper(Node):
    def __init__(self):
        super().__init__('site_mapper')
        g = lambda k, v: self.declare_parameter(k, v).value
        self.area = g('area', [-22.0, -21.0, 22.0, 21.0])
        self.see = g('inspect_range', 4.5)
        pad = 3.0
        self.ox, self.oy = self.area[0] - pad, self.area[1] - pad
        self.w, self.h = int((self.area[2] - self.area[0] + 2 * pad) / RES), int((self.area[3] - self.area[1] + 2 * pad) / RES)
        self.log = np.zeros((self.h, self.w), np.float32)
        self.known = np.zeros((self.h, self.w), bool)
        self.seen = np.zeros((self.h, self.w), np.uint8)
        self.fence = np.ones((self.h, self.w), bool)
        p = int(pad / RES)
        self.fence[p:-p, p:-p] = False
        self.tf = Buffer()
        TransformListener(self.tf, self)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub, self.pub_seen = self.create_publisher(OccupancyGrid, '/map', q), self.create_publisher(OccupancyGrid, '/seen_map', q)
        self.keep = []
        for s, f in (('lidar', self.on_lidar), ('depth', self.on_depth)):
            a = ApproximateTimeSynchronizer([Subscriber(self, PointCloud2, f'/terrain/{s}_obstacles'), Subscriber(self, PointCloud2, f'/terrain/{s}_ground')], 5, 0.02)
            a.registerCallback(f)
            self.keep.append(a)
        self.small = np.zeros((0, 3), np.float32)
        self.create_subscription(PointCloud2, '/objects/obstacles', lambda m: setattr(self, 'small', np.frombuffer(m.data, np.float32).reshape(-1, 3)), 5)
        self.create_timer(1.0, self.publish)

    def cells(self, m):
        """Cloud (odom, height above ground) -> map cells, using the pose at the cloud's own time."""
        t = self.tf.lookup_transform('map', 'odom', Time(), Duration(seconds=0.0)).transform
        yaw = math.atan2(2 * (t.rotation.w * t.rotation.z + t.rotation.x * t.rotation.y), 1 - 2 * (t.rotation.y**2 + t.rotation.z**2))
        p = np.frombuffer(m.data, np.float32).reshape(-1, 3)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = c * p[:, 0] - s * p[:, 1] + t.translation.x, s * p[:, 0] + c * p[:, 1] + t.translation.y
        i, j = ((x - self.ox) / RES).astype(int), ((y - self.oy) / RES).astype(int)
        k = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        flat = np.unique(j[k] * self.w + i[k])
        return flat, x[k], y[k]

    def update(self, obs, gnd, hit, miss):
        try:
            o, _, _ = self.cells(obs)
            g, x, y = self.cells(gnd)
        except TransformException:
            return None
        L, K = self.log.reshape(-1), self.known.reshape(-1)
        g = np.setdiff1d(g, o)
        # ground returns close small gaps between beams (3 x 3), so nearby ground becomes solidly known
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                n = np.clip(g + dj * self.w + di, 0, len(L) - 1)
                K[n] = True
        K[o] = True
        L[o] = np.minimum(L[o] + hit, 4.0)
        L[g] = np.maximum(L[g] - miss, -3.0)
        return g

    def on_lidar(self, obs, gnd):
        self.update(obs, gnd, 0.7, 0.25)

    def on_depth(self, obs, gnd):
        g = self.update(obs, gnd, 0.7, 0.35)
        if g is None or not len(g):
            return
        try:
            b = self.tf.lookup_transform('map', 'base_link', Time()).transform.translation
        except TransformException:
            return
        j, i = np.divmod(g, self.w)
        near = np.hypot(self.ox + (i + .5) * RES - b.x, self.oy + (j + .5) * RES - b.y) < self.see
        S = self.seen.reshape(-1)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                S[np.clip(g[near] + dj * self.w + di, 0, len(S) - 1)] = 1

    def grid(self, data, pub):
        m = OccupancyGrid()
        m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
        m.info.resolution, m.info.width, m.info.height = RES, self.w, self.h
        m.info.origin.position.x, m.info.origin.position.y = self.ox, self.oy
        m.info.origin.orientation.w = 1.0
        m.data = data.astype(np.int8).ravel().tolist()
        pub.publish(m)

    def publish(self):
        out = np.where(self.known, np.where(self.log > 1.0, 100, 0), -1)
        i, j = ((self.small[:, 0] - self.ox) / RES).astype(int), ((self.small[:, 1] - self.oy) / RES).astype(int)
        k = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        out[j[k], i[k]] = 100                                     # recognised small objects stay in the map
        out[self.fence] = 100                                     # geofence
        self.grid(out, self.pub)
        self.grid(np.where(self.seen > 0, 100, 0), self.pub_seen)


rclpy.init()
try:
    rclpy.spin(Mapper())
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
