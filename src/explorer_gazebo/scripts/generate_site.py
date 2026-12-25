#!/usr/bin/env python3
"""Generate the field site: terrain mesh, texture, props and world SDF.

  generate_site.py --seed 1                 mission world -> worlds/site_1.sdf + config/site_1_truth.yaml
  generate_site.py --seed 101 --dataset     denser world with a free camera, for detector training images

Single source of truth for the site. Never edit the generated files by hand.
World frame: ENU, origin = GNSS datum. Truth files are for scoring only, never for the robot.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

PKG = Path(__file__).resolve().parents[1]
CLASSES = ['sample_container', 'plastic_bottle', 'soda_can', 'traffic_cone', 'wooden_crate', 'rock', 'tree']
HALF, RES = 34.0, 0.5
HOME = (-20.0, -18.0)
AREA = [-22.0, -21.0, 22.0, 21.0]      # geofence xmin, ymin, xmax, ymax
DATUM = (14.0, 101.0)                  # [A] arbitrary reference point


class Site:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        n = int(2 * HALF / RES) + 1
        self.ax = np.linspace(-HALF, HALF, n)
        X, Y = np.meshgrid(self.ax, self.ax)
        Z = gaussian_filter(r.normal(size=X.shape), 6) * 0.9          # undulation
        for _ in range(7):                                            # mounds and hollows
            cx, cy = r.uniform(-24, 24, 2)
            s = r.uniform(4, 7)
            a = r.uniform(-0.8, 1.0) * s / 5.0
            Z += a * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * s * s))
        d = np.hypot(X - HOME[0], Y - HOME[1])                        # level pad at home
        w = np.clip((d - 3) / 4, 0, 1)
        w = w * w * (3 - 2 * w)
        self.Z = Z * w
        gy, gx = np.gradient(self.Z, RES)
        self.max_slope = math.degrees(math.atan(np.hypot(gx, gy).max()))
        self.paths = [np.array([HOME, (-10, -10), (0, -4), (8, 6), (18, 14)], float),
                      np.array([(0, -4), (10, -12), (19, -15)], float),
                      np.array([(-10, -10), (-14, 4), (-8, 15)], float)]

    def h(self, x, y):
        """Height on the triangle mesh (same diagonal split as mesh())."""
        u, v = (x + HALF) / RES, (y + HALF) / RES
        i, j = int(u), int(v)
        fu, fv = u - i, v - j
        z = self.Z
        a, b, c, d = z[j, i], z[j, i + 1], z[j + 1, i], z[j + 1, i + 1]
        return float(a + fu * (b - a) + fv * (d - b)) if fu >= fv else float(a + fu * (d - c) + fv * (c - a))

    def normal_rpy(self, x, y, yaw):
        e = 0.25
        gx, gy = (self.h(x + e, y) - self.h(x - e, y)) / (2 * e), (self.h(x, y + e) - self.h(x, y - e)) / (2 * e)
        c, s = math.cos(yaw), math.sin(yaw)
        return math.atan(-s * gx + c * gy), -math.atan(c * gx + s * gy), yaw

    def mesh(self, path):
        n = len(self.ax)
        with open(path, 'w') as f:
            for j in range(n):
                for i in range(n):
                    f.write(f'v {self.ax[i]:.3f} {self.ax[j]:.3f} {self.Z[j, i]:.4f}\n')
            for j in range(n):
                for i in range(n):
                    f.write(f'vt {i/(n-1):.5f} {j/(n-1):.5f}\n')
            gy, gx = np.gradient(self.Z, RES)
            for j in range(n):
                for i in range(n):
                    v = np.array([-gx[j, i], -gy[j, i], 1.0])
                    v /= np.linalg.norm(v)
                    f.write(f'vn {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n')
            for j in range(n - 1):
                for i in range(n - 1):
                    a = j * n + i + 1
                    b, c, d = a + 1, a + n, a + n + 1
                    f.write(f'f {a}/{a}/{a} {b}/{b}/{b} {d}/{d}/{d}\nf {a}/{a}/{a} {d}/{d}/{d} {c}/{c}/{c}\n')

    def texture(self, path, n=2048):
        r = self.rng
        px = np.linspace(-HALF, HALF, n)
        X, Y = np.meshgrid(px, px)
        fine = r.normal(size=(n, n))
        coarse = gaussian_filter(r.normal(size=(n, n)), 40)
        coarse /= coarse.std()
        mid = gaussian_filter(fine, 3)
        mid /= mid.std()
        tone = r.uniform(0.85, 1.15)
        grass = np.array([78, 104, 46]) * tone
        dry = np.array([140, 128, 72]) * tone
        dirt = np.array([140, 104, 70]) * r.uniform(0.85, 1.15)
        k = np.clip(0.4 + 0.3 * coarse, 0, 1)[..., None]
        img = grass * (1 - k) + dry * k
        dist = np.full((n, n), 1e9)
        for p in self.paths:
            for a, b in zip(p[:-1], p[1:]):
                ab = b - a
                t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / (ab @ ab), 0, 1)
                dist = np.minimum(dist, np.hypot(X - a[0] - t * ab[0], Y - a[1] - t * ab[1]))
        m = np.clip((1.5 + 0.3 * mid - dist) / 0.5, 0, 1)[..., None]
        img = img * (1 - m) + dirt * m
        img = img * (1 + 0.10 * mid[..., None] + 0.07 * fine[..., None])
        Image.fromarray(np.flipud(np.clip(img, 0, 255)).astype('uint8')).save(path, quality=92)


def icosphere(sub=2):
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [np.array(a) / np.linalg.norm(a) for a in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(sub):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            x, y, z = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        f = nf
    return np.array(v), np.array(f)


def write_stl(path, v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(f), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = n, t
    with open(path, 'wb') as fh:
        fh.write(b'\0' * 80 + np.uint32(len(f)).tobytes() + rec.tobytes())


def shared_meshes(out):
    """Rock, crown and cone meshes shared by every site (fixed seed)."""
    out.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(7)
    for k in range(6):
        v, f = icosphere(3)
        d = np.ones(len(v))
        for _ in range(9):
            a = r.normal(size=3)
            a /= np.linalg.norm(a)
            d = np.minimum(d, r.uniform(0.62, 0.95) / np.clip(v @ a, 1e-3, None))      # planar cuts
        v = v * d[:, None] * np.array([1, r.uniform(0.65, 0.95), r.uniform(0.55, 0.85)])
        write_stl(out / f'rock_{k}.stl', v, f)
    for k in range(3):
        v, f = icosphere(3)
        d = 1 + 0.16 * np.sin(v @ r.normal(size=3) * 6) + 0.12 * np.sin(v @ r.normal(size=3) * 9) + r.normal(size=len(v)) * 0.05
        write_stl(out / f'crown_{k}.stl', v * d[:, None], f)
    for name, z0, z1 in (('cone_a', 0.03, 0.22), ('cone_b', 0.22, 0.34), ('cone_c', 0.34, 0.50)):
        rad = lambda z: 0.14 - 0.115 * (z / 0.5)
        a = np.linspace(0, 2 * np.pi, 33)[:-1]
        v = np.r_[np.c_[rad(z0) * np.cos(a), rad(z0) * np.sin(a), np.full(32, z0)], np.c_[rad(z1) * np.cos(a), rad(z1) * np.sin(a), np.full(32, z1)], [[0, 0, z1]]]
        f = []
        for i in range(32):
            j = (i + 1) % 32
            f += [(i, j, 32 + j), (i, 32 + j, 32 + i), (32 + i, 32 + j, 64)]
        write_stl(out / f'{name}.stl', v, np.array(f))


def mat(c, rough=0.8, metal=0.0, alpha=1.0):
    c = ' '.join(f'{v:.3f}' for v in c)
    tr = f'<transparency>{1-alpha:.2f}</transparency>' if alpha < 1 else ''
    return f'<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>0.2 0.2 0.2 1</specular><pbr><metal><roughness>{rough}</roughness><metalness>{metal}</metalness></metal></pbr></material>{tr}'


def cyl(r, l):
    return f'<geometry><cylinder><radius>{r}</radius><length>{l}</length></cylinder></geometry>'


def box(x, y, z):
    return f'<geometry><box><size>{x} {y} {z}</size></box></geometry>'


def stl(name, s):
    s = s if isinstance(s, str) else f'{s} {s} {s}'
    return f'<geometry><mesh><uri>model://explorer_gazebo/worlds/meshes/{name}.stl</uri><scale>{s}</scale></mesh></geometry>'


class World:
    def __init__(self, site):
        self.site, self.xml, self.truth, self.n = site, [], [], {}
        self.frozen = False
        self.r = site.rng

    def model(self, cls, x, y, visuals, collisions, static=True, mass=1.0, inertia=(1e-3,) * 3, com=0.0, yaw=None, tilt=True, extra_rpy=(0, 0, 0), dz=0.0, size=0.0):
        k = self.n[cls] = self.n.get(cls, 0) + 1
        name = f'{cls}_{k}'
        yaw = self.r.uniform(-math.pi, math.pi) if yaw is None else yaw
        roll, pitch, yaw = self.site.normal_rpy(x, y, yaw) if tilt else (0, 0, yaw)
        z = self.site.h(x, y) + dz
        label = CLASSES.index(cls) + 1 if cls in CLASSES else 0
        lab = f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{label}</label></plugin>' if label else ''
        if cls == 'sample_container' and not static:                 # true pose, read only by score_run.py
            lab += '<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>world</odom_frame><robot_base_frame>link</robot_base_frame><odom_topic>/ground_truth/container</odom_topic><odom_publish_frequency>10</odom_publish_frequency><dimensions>3</dimensions></plugin>'
        v = ''.join(f'<visual name="v{i}">{p}{g}{m}</visual>' for i, (p, g, m) in enumerate(visuals))
        surf = '<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>'
        c = ''.join(f'<collision name="c{i}">{p}{g}{surf}</collision>' for i, (p, g) in enumerate(collisions))
        a = [roll + extra_rpy[0], pitch + extra_rpy[1], yaw + extra_rpy[2]]
        ine = f'<inertial><pose>0 0 {com} 0 0 0</pose><mass>{mass}</mass><inertia><ixx>{inertia[0]}</ixx><iyy>{inertia[1]}</iyy><izz>{inertia[2]}</izz></inertia></inertial>'
        self.xml.append(f'<model name="{name}"><static>{str(static).lower()}</static><pose>{x:.3f} {y:.3f} {z:.4f} {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}</pose>{lab}<link name="link">{ine}{v}{c}</link></model>')
        self.truth.append(dict(name=name, cls=cls, x=round(x, 3), y=round(y, 3), z=round(z, 3), size=size))

    def P(self, z, x=0, y=0, rpy='0 0 0'):
        return f'<pose>{x} {y} {z} {rpy}</pose>'

    def container(self, x, y):
        o, w = mat((0.95, 0.33, 0.02), 0.5), mat((0.93, 0.93, 0.9), 0.5)
        self.model('sample_container', x, y,
                   [(self.P(0.065), cyl(0.030, 0.13), o), (self.P(0.14), cyl(0.0305, 0.02), w), (self.P(0.07), cyl(0.0304, 0.035), w), (self.P(0.07), cyl(0.0306, 0.008), mat((0.05, 0.05, 0.05)))],
                   [(self.P(0.075), cyl(0.030, 0.15))], static=self.frozen, mass=0.4, inertia=(8.4e-4, 8.4e-4, 1.8e-4), com=0.07, dz=0.002, size=0.03)

    def bottle(self, x, y):
        c = [(0.25, 0.5, 0.8), (0.75, 0.88, 0.92), (0.2, 0.6, 0.35)][self.r.integers(3)]
        lie = self.r.random() < 0.5
        m = mat(c, 0.15, 0, 0.7)
        self.model('plastic_bottle', x, y,
                   [(self.P(0.08), cyl(0.033, 0.16), m), (self.P(0.175), cyl(0.022, 0.03), m), (self.P(0.20), cyl(0.014, 0.02), mat([(0.1, 0.2, 0.7), (0.9, 0.9, 0.9), (0.8, 0.1, 0.1)][self.r.integers(3)])), (self.P(0.09), cyl(0.0335, 0.05), mat(self.r.uniform(0.2, 0.95, 3), 0.6))],
                   [(self.P(0.10), cyl(0.033, 0.20))], extra_rpy=(math.pi / 2, 0, 0) if lie else (0, 0, 0), dz=0.033 if lie else 0, size=0.033)

    def can(self, x, y):
        c = [(0.75, 0.04, 0.05), (0.05, 0.15, 0.65), (0.05, 0.5, 0.15), (0.75, 0.75, 0.78)][self.r.integers(4)]
        al = mat((0.8, 0.8, 0.82), 0.3, 0.8)
        lie = self.r.random() < 0.4
        self.model('soda_can', x, y, [(self.P(0.06), cyl(0.033, 0.104), mat(c, 0.35, 0.3)), (self.P(0.116), cyl(0.029, 0.008), al), (self.P(0.004), cyl(0.029, 0.008), al)],
                   [(self.P(0.06), cyl(0.033, 0.12))], extra_rpy=(math.pi / 2, 0, 0) if lie else (0, 0, 0), dz=0.033 if lie else 0, size=0.033)

    def cone(self, x, y):
        o, w = mat((0.95, 0.22, 0.03), 0.6), mat((0.92, 0.92, 0.92), 0.4)
        self.model('traffic_cone', x, y, [(self.P(0.015), box(0.34, 0.34, 0.03), o), (self.P(0), stl('cone_a', 1), o), (self.P(0), stl('cone_b', 1), w), (self.P(0), stl('cone_c', 1), o)],
                   [(self.P(0.015), box(0.34, 0.34, 0.03)), (self.P(0.25), cyl(0.09, 0.5))], size=0.17)

    def crate(self, x, y):
        s = self.r.uniform(0.85, 1.25)
        L, W, H = 0.55 * s, 0.40 * s, 0.36 * s
        t = self.r.uniform(0.85, 1.15)
        a, b = mat(np.array((0.62, 0.44, 0.25)) * t), mat(np.array((0.42, 0.29, 0.16)) * t)
        v = [(self.P(H / 2), box(L * .96, W * .96, H * .97), b)]
        for i in range(3):
            v.append((self.P(H * (0.17 + 0.33 * i)), box(L, W, H * 0.27), a))
        self.model('wooden_crate', x, y, v, [(self.P(H / 2), box(L, W, H))], size=max(L, W) / 2)

    def rock(self, x, y, s=None):
        s = self.r.uniform(0.25, 0.9) if s is None else s
        g = self.r.uniform(0.32, 0.55)
        c = np.array([g, g * self.r.uniform(0.92, 1.0), g * self.r.uniform(0.8, 0.95)])
        m = stl(f'rock_{self.r.integers(6)}', round(s, 3))
        self.model('rock', x, y, [(self.P(s * 0.25), m, mat(c, 0.95))], [(self.P(s * 0.25), m)], size=s)

    def tree(self, x, y, s=None):
        s = self.r.uniform(0.8, 1.3) if s is None else s
        H = 2.6 * s
        g = np.array([0.13, 0.30, 0.08]) * self.r.uniform(0.7, 1.4)
        bark = mat(np.array((0.33, 0.23, 0.15)) * self.r.uniform(0.8, 1.2), 0.95)
        v = [(self.P(H / 2), cyl(round(0.13 * s, 3), H), bark)]
        for _ in range(4):
            a, q, e = self.r.uniform(0, 6.28), self.r.uniform(0, 0.7) * s, self.r.uniform(0.9, 1.3) * s
            v.append((self.P(round(H + self.r.uniform(-0.1, 0.9) * s, 3), round(q * math.cos(a), 3), round(q * math.sin(a), 3)),
                      stl(f'crown_{self.r.integers(3)}', f'{e:.3f} {e:.3f} {e*0.75:.3f}'), mat(g * self.r.uniform(0.85, 1.15), 0.95)))
        self.model('tree', x, y, v, [(self.P(H / 2), cyl(round(0.13 * s, 3), H))], tilt=False, dz=-0.05, size=round(0.13 * s, 3))


def place(rng, taken, clear, box_=AREA, margin=1.5):
    for _ in range(5000):
        x, y = rng.uniform(box_[0] + margin, box_[2] - margin), rng.uniform(box_[1] + margin, box_[3] - margin)
        if all(math.hypot(x - a, y - b) > clear + c for a, b, c in taken):
            taken.append((x, y, clear))
            return x, y
    raise RuntimeError('no room')


SENSORS = '''<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
<plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
<plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
<plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>'''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--dataset', action='store_true')
    a = p.parse_args()
    out = PKG / 'worlds'
    name = f'{"dataset" if a.dataset else "site"}_{a.seed}'
    shared_meshes(out / 'meshes')
    site = Site(a.seed)
    site.mesh(out / 'meshes' / f'{name}.obj')
    site.texture(out / 'meshes' / f'{name}.jpg')
    w, r = World(site), site.rng
    w.frozen = a.dataset              # nothing needs to move in image worlds
    taken = [(*HOME, 3.5)]
    far = lambda x, y: math.hypot(x - HOME[0], y - HOME[1])
    k = 3 if a.dataset else 1
    for _ in range(16):
        w.tree(*place(r, taken, 2.2 if not a.dataset else 1.6))
    for _ in range(18 if not a.dataset else 26):
        s = r.uniform(0.25, 0.9)
        w.rock(*place(r, taken, 1.0 + s if not a.dataset else 0.6 + s / 2), s)
    for _ in range(3 * k):
        w.crate(*place(r, taken, 1.2))
    for _ in range(4 * k):
        w.cone(*place(r, taken, 1.0))
    for _ in range(4 * k * 2):
        w.bottle(*place(r, taken, 0.8))
    for _ in range(4 * k * 2):
        w.can(*place(r, taken, 0.8))
    for i in range(1 if not a.dataset else 24):
        for _ in range(1000):
            q = place(r, taken, 1.6 if not a.dataset else 0.5)
            if a.dataset or far(*q) > 15:
                break
            taken.pop()
        w.container(*q)
    sun = (r.uniform(-0.6, 0.6), r.uniform(-0.6, 0.6)) if a.dataset or a.seed != 1 else (-0.4, 0.3)
    bright = r.uniform(0.6, 1.0) if a.dataset else 0.95
    hz = site.h(*HOME)
    home = '' if a.dataset else f'''<model name="home_pad"><static>true</static><pose>{HOME[0]} {HOME[1]} {hz} 0 0 0</pose><link name="l">
<visual name="ring"><pose>0 0 0.004 0 0 0</pose>{cyl(1.0, 0.008)}{mat((0.1, 0.35, 0.75))}</visual><visual name="in"><pose>0 0 0.007 0 0 0</pose>{cyl(0.85, 0.008)}{mat((0.85, 0.87, 0.9))}</visual>
<visual name="pole"><pose>-1.6 1.6 1 0 0 0</pose>{cyl(0.03, 2)}{mat((0.8, 0.8, 0.8))}</visual><collision name="pole"><pose>-1.6 1.6 1 0 0 0</pose>{cyl(0.03, 2)}</collision>
<visual name="flag"><pose>-1.3 1.6 1.8 0 0 0</pose>{box(0.6, 0.01, 0.35)}{mat((0.1, 0.35, 0.75))}</visual></link></model>'''
    cam = ''
    if a.dataset:
        common = '<update_rate>10</update_rate><pose>0 0 0 0 0 0</pose>'
        img = '<horizontal_fov>1.5708</horizontal_fov><image><width>1280</width><height>800</height></image><clip><near>0.1</near><far>60</far></clip>'
        cam = f'''<model name="rig"><static>true</static><pose>0 0 3 0 0.5 0</pose><link name="l">
<sensor name="rgb" type="camera">{common}<topic>rgb</topic><camera>{img}<noise><type>gaussian</type><mean>0</mean><stddev>0.006</stddev></noise></camera></sensor>
<sensor name="boxes" type="boundingbox_camera">{common}<topic>boxes</topic><camera><box_type>visible_2d</box_type>{img}</camera></sensor></link></model>'''
    gui = '''<gui><plugin filename="MinimalScene" name="3D View"><gz-gui><property type="bool" key="showTitleBar">false</property><property type="string" key="state">docked</property></gz-gui>
<engine>ogre2</engine><scene>scene</scene><ambient_light>0.5 0.5 0.5</ambient_light><background_color>0.6 0.75 0.9</background_color><camera_pose>-25 -24 6 0 0.45 0.8</camera_pose></plugin>
<plugin filename="EntityContextMenuPlugin" name="Entity context menu"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="GzSceneManager" name="Scene Manager"><gz-gui><property key="resizable" type="bool">false</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="state" type="string">floating</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="InteractiveViewControl" name="Interactive view control"><gz-gui><property key="resizable" type="bool">false</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="state" type="string">floating</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="CameraTracking" name="Camera Tracking"><gz-gui><property key="resizable" type="bool">false</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="state" type="string">floating</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
<plugin filename="WorldControl" name="World control"><gz-gui><property type="bool" key="showTitleBar">false</property><property type="bool" key="resizable">false</property><property type="double" key="height">72</property><property type="double" key="z">1</property><property type="string" key="state">floating</property><anchors target="3D View"><line own="left" target="left"/><line own="bottom" target="bottom"/></anchors></gz-gui><play_pause>true</play_pause><step>true</step><start_paused>false</start_paused></plugin>
<plugin filename="WorldStats" name="World stats"><gz-gui><property type="bool" key="showTitleBar">false</property><property type="bool" key="resizable">false</property><property type="double" key="height">110</property><property type="double" key="width">290</property><property type="double" key="z">1</property><property type="string" key="state">floating</property><anchors target="3D View"><line own="right" target="right"/><line own="bottom" target="bottom"/></anchors></gz-gui><sim_time>true</sim_time><real_time>true</real_time><real_time_factor>true</real_time_factor></plugin></gui>'''
    sdf = f'''<?xml version="1.0"?>
<!-- GENERATED by generate_site.py --seed {a.seed}{" --dataset" if a.dataset else ""}. Do not edit. -->
<sdf version="1.10"><world name="field_site">
<physics name="p" type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
{SENSORS}
<spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation><latitude_deg>{DATUM[0]}</latitude_deg><longitude_deg>{DATUM[1]}</longitude_deg><elevation>0</elevation><heading_deg>0</heading_deg></spherical_coordinates>
<scene><ambient>0.55 0.56 0.6 1</ambient><background>0.6 0.75 0.9 1</background><sky/><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 20 0 0 0</pose><diffuse>{bright} {bright} {bright*0.95} 1</diffuse><specular>0.3 0.3 0.3 1</specular><direction>{sun[0]:.2f} {sun[1]:.2f} -0.85</direction></light>
{"" if a.dataset else gui}
<model name="terrain"><static>true</static><link name="l"><collision name="c"><geometry><mesh><uri>model://explorer_gazebo/worlds/meshes/{name}.obj</uri></mesh></geometry><surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>
<visual name="v"><geometry><mesh><uri>model://explorer_gazebo/worlds/meshes/{name}.obj</uri></mesh></geometry><material><diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>model://explorer_gazebo/worlds/meshes/{name}.jpg</albedo_map><roughness>0.95</roughness><metalness>0</metalness></metal></pbr></material></visual></link></model>
{home}{cam}
{chr(10).join(w.xml)}
</world></sdf>
'''
    (out / f'{name}.sdf').write_text(sdf)
    truth = dict(seed=a.seed, home=dict(x=HOME[0], y=HOME[1], z=round(hz, 3), yaw=0.8), area=AREA, datum=list(DATUM), max_slope_deg=round(site.max_slope, 1), objects=w.truth)
    (PKG / 'config' / f'{name}_truth.yaml').write_text(yaml.safe_dump(truth, sort_keys=False))
    np.save(out / 'meshes' / f'{name}_z.npy', site.Z)
    t = [o for o in w.truth if o['cls'] == 'sample_container'][0]
    print(f'{name}: max slope {site.max_slope:.1f} deg, {len(w.truth)} objects, first container ({t["x"]}, {t["y"]})')


if __name__ == '__main__':
    main()
