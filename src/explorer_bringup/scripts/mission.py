#!/usr/bin/env python3
"""Sample-return mission: explore, recognise the sample container, pick it up, bring it home.

EXPLORE -> APPROACH -> IDENTIFY -> ALIGN -> PICK -> STORE -> RETURN -> DONE
Uses only what the real robot would know (EKF pose, live map, detections). Ground truth is never read here.
"""
import json
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker

from explorer_manipulation.arm import Arm, ArmError

TARGET = 'sample_container'
K = 4                                   # planning grid = 0.4 m
PICK_X = 0.79                           # object distance ahead of base_link when picking
wrap = lambda a: math.atan2(math.sin(a), math.cos(a))


class Mission(Node):
    def __init__(self):
        super().__init__('mission')
        g = lambda k, v: self.declare_parameter(k, v).value
        self.report_file = g('report', '')
        self.max_minutes = g('max_minutes', 30.0)
        self.cb = ReentrantCallbackGroup()
        self._default_callback_group = self.cb
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = self.seen = None
        self.objects, self.dets, self.sights = [], [], []
        self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'map', m), latched)
        self.create_subscription(OccupancyGrid, '/seen_map', lambda m: setattr(self, 'seen', m), latched)
        self.create_subscription(Detection3DArray, '/objects/map', lambda m: setattr(self, 'objects', m.detections), 5)
        self.create_subscription(Detection3DArray, '/objects/detections', self.on_det, 5)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.cmd = self.create_publisher(TwistStamped, '/cmd_vel_nav', 5)
        self.pub_state = self.create_publisher(String, '/mission/state', latched)
        self.pub_view, self.pub_text = self.create_publisher(PoseStamped, '/mission/goal', latched), self.create_publisher(Marker, '/mission/status_marker', 5)
        self.pub_trail, self.trail = self.create_publisher(Path, '/mission/trail', latched), Path()
        self.create_timer(0.5, self.on_tick)
        self.arm = Arm(self)
        self.state, self.t0, self.log, self.rejected = 'INIT', None, [], []
        self.dist, self.last = 0.0, None

    # -- helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, s):
        self.get_clock().sleep_for(Duration(seconds=s))

    def set(self, state, note=''):
        self.state, self.note = state, note
        t = self.now() - (self.t0 or self.now())
        self.log.append(dict(t=round(t, 1), state=state, note=note))
        self.get_logger().info(f'[{t:6.1f} s] {state} {note}')
        self.pub_state.publish(String(data=f'{state} {note}'))

    def pose(self, frame='map'):
        for _ in range(100):
            try:
                t = self.tf.lookup_transform(frame, 'base_link', rclpy.time.Time()).transform
                q = t.rotation
                return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
            except TransformException:
                time.sleep(0.05)
        raise RuntimeError(f'no {frame} pose')

    @staticmethod
    def matrix(t):
        q, p = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]), np.array([p.x, p.y, p.z])

    def on_det(self, m):
        """Keep target sightings in the odom frame, so robot motion during the 0.5 s of image processing cancels out."""
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        for d in m.detections:
            h, p = d.results[0].hypothesis, d.results[0].pose.pose.position
            if math.hypot(p.x, p.y) > 3.0:
                continue
            try:
                R, o = self.matrix(self.tf.lookup_transform('odom', 'base_link', m.header.stamp))
            except TransformException:
                return
            q = R @ [p.x, p.y, p.z] + o
            self.sights = [k for k in self.sights if t - k[0] < 5] + [(t, q, h.class_id, h.score)]
            if h.class_id == TARGET:
                self.dets = [k for k in self.dets if t - k[0] < 5] + [(t, q)]

    def on_tick(self):
        if self.t0 is None:
            return
        try:
            t = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform.translation
        except TransformException:
            return
        if self.last is None or math.hypot(t.x - self.last[0], t.y - self.last[1]) > 0.15:
            if self.last:
                self.dist += math.hypot(t.x - self.last[0], t.y - self.last[1])
            self.last = (t.x, t.y)
            p = PoseStamped()
            p.header.frame_id = self.trail.header.frame_id = 'map'
            p.pose.position.x, p.pose.position.y, p.pose.position.z = t.x, t.y, t.z
            p.pose.orientation.w = 1.0
            self.trail.poses.append(p)
            self.pub_trail.publish(self.trail)
        m = Marker(type=Marker.TEXT_VIEW_FACING, ns='state')
        m.header.frame_id = 'base_link'
        m.pose.position.z, m.scale.z, m.pose.orientation.w = 1.7, 0.45, 1.0
        m.color.r = m.color.g = m.color.b = m.color.a = 1.0
        m.text = self.state
        self.pub_text.publish(m)

    def grid(self):
        """0.4 m planning grid: traversable mask, unseen mask, origin."""
        m, s = self.map, self.seen
        h, w, r = m.info.height, m.info.width, m.info.resolution
        occ = np.array(m.data, np.int8).reshape(h, w)
        seen = np.array(s.data, np.int8).reshape(h, w) > 0
        clear = distance_transform_edt(occ != 100) * r
        H, W = h // K, w // K
        block = lambda a, f: f(a[:H * K, :W * K].reshape(H, K, W, K), axis=(1, 3))
        return dict(clear=block(clear, np.min), known=block(occ >= 0, np.mean) > 0.6, unseen=block(~seen & (clear > 0.05), np.mean) > 0.5,
                    ox=m.info.origin.position.x, oy=m.info.origin.position.y, res=r * K, H=H, W=W)

    def travel(self, g, x, y):
        """Path length from (x, y) to every cell, through known free ground."""
        H, W = g['H'], g['W']
        ok = g['known'] & (g['clear'] > 0.60)
        i0, j0 = int((x - g['ox']) / g['res']), int((y - g['oy']) / g['res'])
        ok[max(j0 - 2, 0):j0 + 3, max(i0 - 2, 0):i0 + 3] = True
        idx = np.arange(H * W).reshape(H, W)
        a, b, c = [], [], []
        pen = 1 + 1.5 * np.clip(1.4 - g['clear'], 0, 1)
        for dj, di, d in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414)):
            A = (slice(0, H - dj), slice(max(0, -di), W - max(0, di)))
            B_ = (slice(dj, H), slice(max(0, di), W - max(0, -di)))
            k = ok[A] & ok[B_]
            a.append(idx[A][k]); b.append(idx[B_][k]); c.append(d * g['res'] * (pen[A][k] + pen[B_][k]) / 2)
        G = coo_matrix((np.concatenate(c), (np.concatenate(a), np.concatenate(b))), shape=(H * W, H * W))
        return dijkstra(G, directed=False, indices=j0 * W + i0).reshape(H, W), ok

    def view_gain(self, g, x, y, yaw):
        J, I = np.nonzero(g['unseen'])
        dx, dy = g['ox'] + (I + .5) * g['res'] - x, g['oy'] + (J + .5) * g['res'] - y
        d = np.hypot(dx, dy)
        a = np.abs(np.arctan2(np.sin(np.arctan2(dy, dx) - yaw), np.cos(np.arctan2(dy, dx) - yaw)))
        return ((d > 0.8) & (d < 4.4) & (a < 0.70)).sum() * g['res']**2

    def sweep_gain(self, g, x, y, px, py, yaw):
        """New ground the camera would inspect while driving to (px, py) plus the view on arrival, in m2."""
        J, I = np.nonzero(g['unseen'])
        cx, cy = g['ox'] + (I + .5) * g['res'], g['oy'] + (J + .5) * g['res']
        vx, vy = px - x, py - y
        L2 = vx * vx + vy * vy + 1e-6
        t = ((cx - x) * vx + (cy - y) * vy) / L2
        side = np.abs((cx - x) * vy - (cy - y) * vx) / math.sqrt(L2)
        swath = (t > 0) & (t < 1) & (side < 2.2)
        dx, dy = cx - px, cy - py
        d = np.hypot(dx, dy)
        a = np.abs((np.arctan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi)
        return (swath | ((d > 0.8) & (d < 4.4) & (a < 0.70))).sum() * g['res']**2

    def next_view(self, blocked):
        """Viewpoint with the best (new ground inspected) / (time to get there) ratio."""
        g = self.grid()
        x, y, yaw = self.pose()
        D, _ = self.travel(g, x, y)
        J, I = np.nonzero(np.isfinite(D) & (g['clear'] > 0.85))
        if not len(I):
            return None
        k = np.random.default_rng(len(self.log)).permutation(len(I))[:700]
        best = None
        for j, i in zip(J[k], I[k]):
            px, py = g['ox'] + (i + .5) * g['res'], g['oy'] + (j + .5) * g['res']
            if any(math.hypot(px - a, py - b) < 0.8 for a, b in blocked):
                continue
            travel, line, far = D[j, i], math.atan2(py - y, px - x), math.hypot(px - x, py - y) > 1.2
            for h in (line, line + 0.8, line - 0.8, line + 2.0, line - 2.0) if far else np.arange(8) * math.pi / 4:
                gain = self.sweep_gain(g, x, y, px, py, h)
                if gain < 2.5:
                    continue
                # seconds: 0.7 m/s driving, 0.7 rad/s turning, 5 s to stop and settle
                cost = 5.0 + travel / 0.7 + ((abs(wrap(line - yaw)) + abs(wrap(h - line))) if far else abs(wrap(h - yaw))) / 0.7
                value = gain / cost * math.exp(-travel / 30)          # finish the neighbourhood before crossing the site
                if best is None or value > best[0]:
                    best = (value, px, py, wrap(h), gain)
        return best

    # -- driving
    def go(self, x, y, yaw, stop=None, timeout=240.0):
        """Navigate; returns 'ok', 'failed' or whatever stop() returned."""
        p = PoseStamped()
        p.header.frame_id, p.header.stamp = 'map', self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_view.publish(p)
        h = Arm.wait(self.nav.send_goal_async(NavigateToPose.Goal(pose=p)), 15, 'navigate')
        if not h.accepted:
            return 'failed'
        f, t = h.get_result_async(), self.now()
        spot = (*self.pose()[:2], t)                              # watchdog: Nav2's own check misses circling and wheel slip
        while not f.done():
            self.sleep(0.2)
            r = stop() if stop else None
            q = self.pose()
            if math.dist(q[:2], spot[:2]) > 1.2:
                spot = (*q[:2], self.now())
            if r is None and (self.now() - t > timeout or self.now() - spot[2] > 35.0):
                self.get_logger().warn(f'no progress near ({q[0]:.1f}, {q[1]:.1f}) towards ({x:.1f}, {y:.1f})')
                r = 'failed'
            if r:
                h.cancel_goal_async()
                e = time.time()
                while not f.done() and time.time() - e < 5:
                    time.sleep(0.05)
                return r
        return 'ok' if f.result().status == 4 else 'failed'

    def twist(self, v, w):
        m = TwistStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), 'base_link'
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.cmd.publish(m)

    def drive(self, dist, v=0.15):
        x0, y0, _ = self.pose('odom')
        t = self.now()
        while self.now() - t < abs(dist) / v + 4:
            x, y, _ = self.pose('odom')
            if math.hypot(x - x0, y - y0) >= abs(dist):
                break
            self.twist(math.copysign(v, dist), 0)
            self.sleep(0.05)
        self.twist(0, 0)

    def home_in(self, hx, hy, tol=0.12, timeout=40.0):
        """Slow final correction, forwards or backwards. Nav2 stops within 0.25 m and turning on the spot drifts a little more."""
        t = self.now()
        while self.now() - t < timeout:
            x, y, yaw = self.pose()
            d = math.hypot(hx - x, hy - y)
            if d < tol or d > 1.5:                                # done, or too far for a move without a planner
                break
            b, way = wrap(math.atan2(hy - y, hx - x) - yaw), 1
            if abs(b) > math.pi / 2:
                b, way = wrap(b + math.pi), -1
            if abs(b) > 0.4:
                self.twist(0, math.copysign(0.4, b))
            else:
                self.twist(way * 0.15, 0.8 * b)
            self.sleep(0.05)
        self.twist(0, 0)
        self.sleep(0.5)

    # -- mission steps
    def target(self):
        for o in self.objects:
            h = o.results[0].hypothesis
            p = o.results[0].pose.pose.position
            if h.class_id == TARGET and h.score > 0.6 and not any(math.hypot(p.x - a, p.y - b) < 0.6 for a, b in self.rejected):
                return p.x, p.y
        return None

    def explore(self):
        blocked = []
        while self.now() - self.t0 < self.max_minutes * 60:
            if self.target():
                return True
            v = self.next_view(blocked)
            if v is None:
                self.set('EXPLORE', 'whole area inspected')
                return False
            _, x, y, h, gain = v
            self.set('EXPLORE', f'view ({x:.1f}, {y:.1f}), {gain:.0f} m2 new')
            tick = [self.now()]

            def stop():
                if self.target():
                    return 'found'
                if self.now() - tick[0] > 3.0:                   # view no longer worth the drive: replan
                    tick[0] = self.now()
                    if self.view_gain(self.grid(), x, y, h) < 1.5:
                        return 'seen'
            r = self.go(x, y, h, stop)
            if r == 'failed':
                blocked.append((x, y))
            elif r == 'ok':
                self.sleep(0.8)
                blocked.append((x, y))
        return False

    def approach(self):
        """Drive to a free spot 1.6 m from the object, facing it."""
        for attempt in range(3):
            tx, ty = self.target() or self.last_target
            self.last_target = (tx, ty)
            x, y, _ = self.pose()
            g = self.grid()
            D, _ = self.travel(g, x, y)
            best = None
            for a in np.arange(24) * math.pi / 12:
                for d in (1.6, 1.9):
                    px, py = tx - d * math.cos(a), ty - d * math.sin(a)
                    i, j = int((px - g['ox']) / g['res']), int((py - g['oy']) / g['res'])
                    if not (0 <= i < g['W'] and 0 <= j < g['H']) or not np.isfinite(D[j, i]) or g['clear'][j, i] < 0.6:
                        continue
                    # the last stretch must be clear of everything but the object
                    q = [(px + s * math.cos(a), py + s * math.sin(a)) for s in np.arange(0, d - 0.75, 0.2)]
                    c = min(g['clear'][int((v - g['oy']) / g['res']), int((u - g['ox']) / g['res'])] for u, v in q)
                    score = D[j, i] + 2.0 * max(0, 0.9 - c) + attempt * 0.3 * abs(wrap(a))
                    if best is None or score < best[0]:
                        best = (score, px, py, a)
            if best is None:
                return False
            self.set('APPROACH', f'object at ({tx:.2f}, {ty:.2f})')

            def close_enough():
                k = self.sighted()                                # whatever class it has: identify() decides that
                return 'ok' if len(k) > 1 and all(math.hypot(q[0][0], q[0][1]) < 2.0 and abs(math.atan2(q[0][1], q[0][0])) < 0.5 for q in k[-2:]) else None
            if self.go(*best[1:], stop=close_enough, timeout=120) == 'ok':
                self.twist(0, 0)
                self.sleep(0.5)
                return True
        return False

    def sighted(self, age=2.0):
        """Near sightings of any class at the place of the target: [(position in base_link, class, score)]."""
        try:
            R, o = self.matrix(self.tf.lookup_transform('base_link', 'odom', rclpy.time.Time()))
            Rm, om = self.matrix(self.tf.lookup_transform('map', 'odom', rclpy.time.Time()))
        except TransformException:
            return []
        now = self.now()
        return [(R @ q + o, c, s) for t, q, c, s in list(self.sights) if now - t < age and math.dist((Rm @ q + om)[:2], self.last_target) < 0.6]

    def identify(self):
        """Second look from close by. Far away a can and a container are a few pixels apart, so the class is decided here, standing still."""
        self.set('IDENTIFY')
        t, k = self.now(), []
        while self.now() - t < 6 and len(k) < 6:
            self.sleep(0.3)
            k = self.sighted(age=self.now() - t)
        votes = {}
        for _, c, s in k:
            votes[c] = votes.get(c, 0) + s
        share = votes.get(TARGET, 0) / max(sum(votes.values()), 1e-6)
        self.set('IDENTIFY', f'{len(k)} close looks, {TARGET} {share*100:.0f}%, best: {max(votes, key=votes.get) if votes else "nothing"}')
        return len(k) >= 3 and share >= 0.7

    def recent(self, n=2, age=2.0):
        """Target position in base_link now, from the sightings of the last few seconds."""
        d = [q[1] for q in self.dets if self.now() - q[0] < age]
        if len(d) < n:
            return None
        R, o = self.matrix(self.tf.lookup_transform('base_link', 'odom', rclpy.time.Time()))
        return R @ np.median(np.array(d[-4:]), axis=0) + o

    def align(self):
        """Visual servoing: bring the object to PICK_X straight ahead. Commands still pass the collision monitor."""
        self.set('ALIGN')
        t, lost = self.now(), self.now()
        while self.now() - t < 60:
            p = self.recent()
            if p is None:
                self.twist(0, 0)
                if self.now() - lost > 6:
                    return False
                self.sleep(0.1)
                continue
            lost = self.now()
            ex, bearing = p[0] - PICK_X, math.atan2(p[1], p[0] - 0.0)
            if abs(ex) < 0.035 and abs(p[1]) < 0.10:
                self.twist(0, 0)
                self.sleep(2.2)
                p = self.recent()
                if p is not None and abs(p[0] - PICK_X) < 0.045 and abs(p[1]) < 0.14:
                    return True
                continue
            if abs(bearing) > 0.25:
                self.twist(0, math.copysign(0.35, bearing))
            else:
                self.twist(np.clip(0.7 * ex, -0.12, 0.25) if abs(ex) > 0.02 else 0, np.clip(1.2 * bearing, -0.35, 0.35))
            self.sleep(0.08)
        self.twist(0, 0)
        return False

    def collect(self):
        for attempt in range(1, 4):
            if not self.align():
                self.set('ALIGN', 'object lost, backing up')
                self.drive(-0.6)
                self.sleep(1.5)
                continue
            p = self.recent(2, 3.0)
            self.set('PICK', f'attempt {attempt}: object at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} in base_link')
            say = lambda s: self.set('PICK', s)
            try:
                if self.arm.pick(*p, say=say):
                    self.set('STORE', 'object held')
                    if self.arm.store(say=lambda s: self.set('STORE', s)):
                        self.sleep(1.0)
                        return attempt
                    self.set('STORE', 'object lost on the way to the tray')
                else:
                    self.set('PICK', 'nothing between the fingers')
            except ArmError as e:
                self.set('PICK', f'arm: {e}')
                try:
                    self.arm.gripper(0.0)
                    self.arm.stow()
                except ArmError as e2:
                    self.set('FAILED', f'arm cannot stow: {e2}')
                    return 0
            self.drive(-0.5)
            self.sleep(1.5)
        return 0

    def run(self):
        while self.now() == 0 or not self.nav.wait_for_server(timeout_sec=1.0):
            time.sleep(0.2)
        assert self.arm.ready(), 'MoveIt or controllers are not available'
        while self.map is None or self.seen is None:
            time.sleep(0.2)
        self.sleep(4.0)                                           # let the GNSS fix settle
        self.arm.gripper(0.0)
        self.arm.stow()
        self.t0 = self.now()
        home = self.pose()
        self.set('START', f'home = ({home[0]:.2f}, {home[1]:.2f})')
        res = dict(success=False, home=home[:2])
        failed = 0
        while failed < 3:
            if not self.explore():
                break
            self.last_target = self.target()
            self.set('FOUND', f'{TARGET} at ({self.last_target[0]:.2f}, {self.last_target[1]:.2f})')
            res.setdefault('found_at_s', round(self.now() - self.t0, 1))
            near = self.approach()
            if near and not self.identify():
                res['misidentified'] = res.get('misidentified', 0) + 1
                self.rejected.append(self.last_target)
                continue
            n = self.collect() if near else 0
            if n:
                res.update(collected=True, pick_attempts=n, collected_at_s=round(self.now() - self.t0, 1))
                break
            self.rejected.append(self.last_target)
            failed += 1
        self.set('RETURN', 'with the sample' if res.get('collected') else 'without a sample')
        for _ in range(6):
            if self.go(*home, timeout=400) == 'ok':
                self.home_in(*home[:2])
                break
            self.drive(-0.6)                                      # free the robot, then plan again
        x, y, _ = self.pose()
        err = math.hypot(x - home[0], y - home[1])
        res.update(home_error_estimated=round(err, 3), distance_m=round(self.dist, 1), duration_s=round(self.now() - self.t0, 1), success=bool(res.get('collected') and err < 0.5), log=self.log)
        self.set('DONE' if res['success'] else 'FAILED', f'{res["duration_s"]:.0f} s, {self.dist:.0f} m, {err:.2f} m from home')
        if self.report_file:
            json.dump(res, open(self.report_file, 'w'), indent=1)


def main():
    rclpy.init()
    n = Mission()
    ex = MultiThreadedExecutor(4)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        n.run()
        time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            n.twist(0, 0)
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
