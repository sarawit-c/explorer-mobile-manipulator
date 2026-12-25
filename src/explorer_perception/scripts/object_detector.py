#!/usr/bin/env python3
"""Recognise objects in the camera image and measure where they are.

in   /camera/image /camera/depth /camera/camera_info
out  /objects/detections   vision_msgs/Detection3DArray in base_link: class, score, position of the object's ground contact axis
     /objects/image        the camera image with boxes, class names and distances (for RViz)
Runs with the workspace venv (onnxruntime); see launch/bringup.
"""
import math
from pathlib import Path

import cv2
import message_filters
import numpy as np
import onnxruntime as ort
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

NAMES = ['', 'sample_container', 'plastic_bottle', 'soda_can', 'traffic_cone', 'wooden_crate', 'rock', 'tree']
COLORS = [(0,)*3, (255, 120, 0), (60, 170, 255), (255, 60, 60), (255, 200, 0), (190, 130, 70), (190, 190, 190), (60, 200, 60)]
RADIUS = {'sample_container': 0.030, 'plastic_bottle': 0.033, 'soda_can': 0.033, 'traffic_cone': 0.10, 'wooden_crate': 0.2, 'rock': 0.2, 'tree': 0.13}


class Detector(Node):
    def __init__(self):
        super().__init__('object_detector')
        g = lambda k, v: self.declare_parameter(k, v).value
        self.min_score = g('min_score', 0.6)
        self.max_range = g('max_range', 9.0)
        o = ort.SessionOptions()
        o.intra_op_num_threads = g('threads', 5)
        o.inter_op_num_threads = 1
        o.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.net = ort.InferenceSession(str(Path(get_package_share_directory('explorer_perception')) / 'models/detector.onnx'), o, providers=['CPUExecutionProvider'])
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        s = [message_filters.Subscriber(self, t, n, qos_profile=q) for t, n in ((Image, '/camera/image'), (Image, '/camera/depth'), (CameraInfo, '/camera/camera_info'))]
        self.sync = message_filters.TimeSynchronizer(s, 3)
        self.sync.registerCallback(self.on_frame)
        self.pub = self.create_publisher(Detection3DArray, '/objects/detections', 5)
        self.pub_im = self.create_publisher(Image, '/objects/image', 2)
        self.get_logger().info('detector ready')

    def on_frame(self, im, dm, info):
        rgb = np.frombuffer(im.data, np.uint8).reshape(im.height, im.width, 3)
        z = np.frombuffer(dm.data, np.float32).reshape(dm.height, dm.width)
        boxes, labels, scores = self.net.run(None, {'image': (rgb.transpose(2, 0, 1).astype(np.float32) / 255)})
        try:
            t = self.tf.lookup_transform('base_link', 'camera_optical_frame', rclpy.time.Time()).transform
        except TransformException:
            return
        q, p = t.rotation, t.translation
        x, y, zz, w = q.x, q.y, q.z, q.w
        R = np.array([[1-2*(y*y+zz*zz), 2*(x*y-zz*w), 2*(x*zz+y*w)], [2*(x*y+zz*w), 1-2*(x*x+zz*zz), 2*(y*zz-x*w)], [2*(x*zz-y*w), 2*(y*zz+x*w), 1-2*(x*x+y*y)]])
        out = Detection3DArray()
        out.header.stamp, out.header.frame_id = im.header.stamp, 'base_link'
        canvas = rgb.copy()
        kept = []
        for b, l, s in sorted(zip(boxes, labels, scores), key=lambda k: -k[2]):
            if s < self.min_score or any(self.iou(b, k) > 0.6 for k in kept):       # one name per object
                continue
            kept.append(b)
            name = NAMES[l]
            pos, dist = self.locate(z, b, info.k, name)
            if pos is not None:
                ray = R @ pos
                # the ray meets the surface; follow it on to the object's vertical axis, one radius further horizontally
                P = ray * (1 + RADIUS[name] / max(np.linalg.norm(ray[:2]), 0.1)) + [p.x, p.y, p.z]
                d = Detection3D(header=out.header)
                h = ObjectHypothesisWithPose()
                h.hypothesis.class_id, h.hypothesis.score = name, float(s)
                h.pose.pose.position.x, h.pose.pose.position.y, h.pose.pose.position.z = map(float, P)
                h.pose.pose.orientation.w = 1.0
                d.results = [h]
                d.bbox.center = h.pose.pose
                d.bbox.size.x = d.bbox.size.y = float((b[2] - b[0]) * dist / info.k[0])
                d.bbox.size.z = float((b[3] - b[1]) * dist / info.k[4])
                out.detections.append(d)
            c = COLORS[l]
            cv2.rectangle(canvas, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 3)
            text = f'{name} {s*100:.0f}%' + (f' {dist:.1f} m' if pos is not None else '')
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = int(b[1]) - 6 if b[1] > 30 else int(b[3]) + th + 6
            cv2.rectangle(canvas, (int(b[0]), ty - th - 4), (int(b[0]) + tw, ty + 4), c, -1)
            cv2.putText(canvas, text, (int(b[0]), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        self.pub.publish(out)
        if self.pub_im.get_subscription_count():
            half = cv2.resize(canvas, (960, 600), interpolation=cv2.INTER_AREA)
            self.pub_im.publish(Image(header=im.header, height=600, width=960, encoding='rgb8', step=2880, data=half.tobytes()))

    @staticmethod
    def iou(a, b):
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        i = max(w, 0) * max(h, 0)
        return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

    def locate(self, z, b, k, name):
        """Median depth of the box's central part -> 3-D point on its visible surface (optical frame)."""
        x0, y0, x1, y1 = b
        w, h = x1 - x0, y1 - y0
        u0, u1 = int(x0 + .3 * w), int(math.ceil(x1 - .3 * w)) + 1
        v0, v1 = int(y0 + .3 * h), int(math.ceil(y1 - .3 * h)) + 1
        r = z[max(v0, 0):v1, max(u0, 0):u1]
        r = r[np.isfinite(r) & (r > 0.25)]
        if len(r) < 3:
            return None, None
        d = float(np.percentile(r, 35))
        if d > self.max_range:
            return None, None
        ray = np.array([((x0 + x1) / 2 - k[2]) / k[0], ((y0 + y1) / 2 - k[5]) / k[4], 1.0])
        P = ray * d
        return P, float(np.linalg.norm(P))


rclpy.init()
try:
    rclpy.spin(Detector())
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
