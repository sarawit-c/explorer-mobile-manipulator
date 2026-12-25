#!/usr/bin/env python3
"""Fuse single-frame detections into a list of objects on the map, with class voting.

out  /objects/map       vision_msgs/Detection3DArray in map (id = object number, score = vote share of the class)
     /objects/markers   labelled shapes for RViz
     /objects/obstacles small objects as points for the costmaps: LiDAR rays that pass beside them would erase them
An object is confirmed after min_hits sightings, so one wrong frame never triggers a pick.
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener
from sensor_msgs.msg import PointCloud2, PointField
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

COLORS = {'sample_container': (1.0, .45, 0.), 'plastic_bottle': (.2, .65, 1.), 'soda_can': (1., .2, .2), 'traffic_cone': (1., .8, 0.), 'wooden_crate': (.75, .5, .25), 'rock': (.75, .75, .75), 'tree': (.2, .8, .2)}
GATE = {'rock': 0.9, 'tree': 0.8, 'wooden_crate': 0.7, 'traffic_cone': 0.5}
SIZE = {'sample_container': (.07, .15), 'plastic_bottle': (.07, .2), 'soda_can': (.07, .12), 'traffic_cone': (.3, .5), 'wooden_crate': (.5, .36), 'rock': (.7, .5), 'tree': (.3, 2.6)}


SMALL = {'sample_container': .07, 'plastic_bottle': .07, 'soda_can': .07, 'traffic_cone': .17}      # keep-out radius [m]


class ObjectMap(Node):
    def __init__(self):
        super().__init__('object_map')
        self.min_hits = self.declare_parameter('min_hits', 3).value
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        self.obj = []
        self.pub, self.pub_m = self.create_publisher(Detection3DArray, '/objects/map', 5), self.create_publisher(MarkerArray, '/objects/markers', 5)
        self.pub_o = self.create_publisher(PointCloud2, '/objects/obstacles', 5)
        self.create_subscription(Detection3DArray, '/objects/detections', self.on_det, 5)
        self.create_timer(0.5, self.publish)

    def on_det(self, m):
        try:
            t = self.tf.lookup_transform('map', m.header.frame_id, m.header.stamp, Duration(seconds=0.1)).transform
        except TransformException:
            return
        q = t.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        for d in m.detections:
            h = d.results[0]
            b = np.array([h.pose.pose.position.x, h.pose.pose.position.y, h.pose.pose.position.z])
            p = R @ b + [t.translation.x, t.translation.y, t.translation.z]
            r, c, s = float(np.hypot(b[0], b[1])), h.hypothesis.class_id, h.hypothesis.score
            gate = GATE.get(c, 0.35) + 0.04 * r
            near = [(math.hypot(*(p - o['p'])[:2]), o) for o in self.obj]
            near = [(e, o) for e, o in near if e < max(gate, GATE.get(self.cls(o)[0], 0.3))]
            wt = 1.0 / (0.05 + 0.03 * r)**2                      # near sightings measure better
            if near:
                o = min(near, key=lambda k: k[0])[1]
                o['w'] = min(o['w'], 30 * wt)
                o['p'] = (o['p'] * o['w'] + p * wt) / (o['w'] + wt)
                o['w'] += wt
                o['hits'] += 1
            else:
                o = dict(id=len(self.obj) + 1, p=p, w=wt, hits=1, votes={}, close=99.0)
                self.obj.append(o)
            o['votes'][c] = o['votes'].get(c, 0) + s * min(1.0, 3.0 / max(r, 0.5))
            o['close'] = min(o['close'], r)

    @staticmethod
    def cls(o):
        c = max(o['votes'], key=o['votes'].get)
        return c, o['votes'][c] / sum(o['votes'].values())

    def publish(self):
        out, mk, pts = Detection3DArray(), MarkerArray(), []
        out.header.frame_id, out.header.stamp = 'map', self.get_clock().now().to_msg()
        mk.markers.append(Marker(action=Marker.DELETEALL))
        for o in self.obj:
            if o['hits'] < self.min_hits:
                continue
            c, share = self.cls(o)
            d, h = Detection3D(header=out.header, id=str(o['id'])), ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = c, share
            h.pose.pose.position.x, h.pose.pose.position.y, h.pose.pose.position.z = map(float, o['p'])
            h.pose.pose.orientation.w = 1.0
            h.pose.covariance[0] = h.pose.covariance[7] = 1.0 / o['w']
            d.results, d.bbox.center = [h], h.pose.pose
            if c in SMALL:
                pts += [(o['p'][0] + SMALL[c] * math.cos(a), o['p'][1] + SMALL[c] * math.sin(a), 0.15) for a in np.arange(8) * math.pi / 4] + [(o['p'][0], o['p'][1], 0.15)]
            out.detections.append(d)
            w_, h_ = SIZE[c]
            for kind in (Marker.CYLINDER, Marker.TEXT_VIEW_FACING):
                m = Marker(header=out.header, id=o['id'], type=kind, ns='shape' if kind == Marker.CYLINDER else 'name')
                m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, o['p'])
                m.pose.orientation.w = 1.0
                m.color.r, m.color.g, m.color.b = COLORS[c]
                m.color.a = 0.8
                if kind == Marker.CYLINDER:
                    m.scale.x = m.scale.y = w_
                    m.scale.z = h_
                else:
                    m.pose.position.z += h_ / 2 + 0.35
                    m.scale.z = 0.55 if c == 'sample_container' else 0.35
                    m.color.a = 1.0
                    m.text = f'{c} {share*100:.0f}%'
                mk.markers.append(m)
        self.pub.publish(out)
        self.pub_m.publish(mk)
        a = np.array(pts, np.float32).reshape(-1, 3)
        self.pub_o.publish(PointCloud2(header=out.header, height=1, width=len(a), point_step=12, row_step=12 * len(a), is_dense=True, data=a.tobytes(),
                                       fields=[PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate('xyz')]))


rclpy.init()
try:
    ex = MultiThreadedExecutor(3)          # TF must keep arriving while a callback waits for it
    ex.add_node(ObjectMap())
    ex.spin()
except (KeyboardInterrupt, ExternalShutdownException):
    pass
