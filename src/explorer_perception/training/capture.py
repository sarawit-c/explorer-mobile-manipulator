#!/usr/bin/env python3
"""Render labelled training images from a dataset world.

  capture.py --seed 101 --n 400 --out ~/explorer_ws/data/train     (starts and stops its own Gazebo)
Camera poses imitate the robot's Gemini: about 0.8 m high, pitched 15-45 deg down, 0.5-7 m from an object.
Labels come from Gazebo's bounding-box camera, so nobody annotates by hand.
"""
import argparse
import glob
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

for p in glob.glob('/opt/ros/jazzy/opt/*/lib/python'):
    sys.path.append(p)
import numpy as np
import yaml
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--n', type=int, default=400)
ap.add_argument('--out', required=True)
a = ap.parse_args()
SRC = Path(__file__).resolve().parents[2]
G = SRC / 'explorer_gazebo'
out = Path(a.out).expanduser()
out.mkdir(parents=True, exist_ok=True)
os.environ['GZ_PARTITION'] = f'cap{a.seed}'
env = dict(os.environ, GZ_SIM_RESOURCE_PATH=str(SRC))
sim = subprocess.Popen(['gz', 'sim', '-r', '-s', '--headless-rendering', str(G / f'worlds/dataset_{a.seed}.sdf')], env=env, start_new_session=True)
truth = yaml.safe_load(open(G / f'config/dataset_{a.seed}_truth.yaml'))
Z = np.load(G / f'worlds/meshes/dataset_{a.seed}_z.npy')
h = lambda x, y: float(Z[int(np.clip(round((y + 34) / .5), 0, 136)), int(np.clip(round((x + 34) / .5), 0, 136))])
rng = np.random.default_rng(a.seed)
last = {}
node = Node()
stamp = lambda m: m.header.stamp.sec + m.header.stamp.nsec * 1e-9
node.subscribe(GzImage, 'rgb', lambda m: last.__setitem__('rgb', (stamp(m), m)))
node.subscribe(AnnotatedAxisAligned2DBox_V, 'boxes', lambda m: last.__setitem__('boxes', (stamp(m), m)))
objs = truth['objects']
small = [o for o in objs if o['cls'] in ('sample_container', 'plastic_bottle', 'soda_can')]
ann = []
try:
    t0 = time.time()
    while len(last) < 2:
        if time.time() - t0 > 60:
            raise RuntimeError('no images')
        time.sleep(0.2)
    while len(ann) < a.n:
        pool = small if rng.random() < 0.65 else objs
        o = pool[rng.integers(len(pool))]
        d = rng.uniform(0.6, 6.5) + o['size']
        b = rng.uniform(-math.pi, math.pi)
        x, y = o['x'] - d * math.cos(b), o['y'] - d * math.sin(b)
        if any(math.hypot(q['x'] - x, q['y'] - y) < q['size'] + 0.35 for q in objs) or max(abs(x), abs(y)) > 32:
            continue
        yaw, pitch = b + rng.uniform(-0.6, 0.6), rng.uniform(0.25, 0.8)
        roll = rng.normal() * 0.05
        cr, sr, cp, sp, cy, sy = math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2), math.sin(pitch/2), math.cos(yaw/2), math.sin(yaw/2)
        m = Pose()
        m.name = 'rig'
        m.position.x, m.position.y, m.position.z = x, y, h(x, y) + rng.uniform(0.7, 0.95)
        m.orientation.w, m.orientation.x = cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy
        m.orientation.y, m.orientation.z = cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy
        ts = max(last['rgb'][0], last['boxes'][0])
        node.request('/world/field_site/set_pose', m, Pose, Boolean, 2000)
        t1 = time.time()
        while min(last['rgb'][0], last['boxes'][0]) < ts + 0.25 or last['rgb'][0] != last['boxes'][0]:   # settled and same frame
            time.sleep(0.004)
            if time.time() - t1 > 20:
                raise RuntimeError('camera stalled')
        im, bx = last['rgb'][1], last['boxes'][1]
        boxes = [[q.box.min_corner.x, q.box.min_corner.y, q.box.max_corner.x, q.box.max_corner.y, q.label] for q in bx.annotated_box]
        boxes = [q for q in boxes if q[2] - q[0] >= 4 and q[3] - q[1] >= 5 and 1 <= q[4] <= 7]
        f = f'{a.seed}_{len(ann):04d}.jpg'
        Image.frombytes('RGB', (im.width, im.height), im.data).save(out / f, quality=93)
        ann.append(dict(file=f, boxes=boxes))
    json.dump(ann, open(out / f'{a.seed}.json', 'w'))
    print(a.seed, 'done', len(ann), 'images in', round(time.time() - t0), 's', flush=True)
finally:
    os.killpg(sim.pid, signal.SIGINT)
    time.sleep(1)
    try:
        os.killpg(sim.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
os._exit(0)
