#!/usr/bin/env python3
"""Replace the heavy vendor collision meshes by small convex hulls (<= ~100 faces). Run once after re-vendoring."""
import re
from pathlib import Path
import numpy as np, trimesh
T = Path(__file__).resolve().parents[1] / 'src/third_party'
i = np.arange(48) + .5; ph = np.arccos(1 - 2*i/48); th = np.pi*(1+5**.5)*i
D = np.c_[np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)]
D = np.r_[D, np.eye(3), -np.eye(3)]
for f in ['kortex_description/arms/gen3/6dof/urdf/gen3_macro.xacro', 'clearpath_platform_description/urdf/a300/drivetrain/motor.urdf.xacro',
          'clearpath_platform_description/urdf/a300/drivetrain/suspension_beam.urdf.xacro']:
    p = T / f; s = p.read_text()
    def coll(m):
        def sub(q):
            pkg, rel = q[1], q[2].replace('${dof}', '6')
            if rel.endswith('_hull.stl'): return q[0]
            v = trimesh.load(T / pkg / rel, force='mesh').vertices
            h = trimesh.convex.convex_hull(v[np.unique((v @ D.T).argmax(0))])
            new = re.sub(r'\.(STL|stl)$', '_hull.stl', rel); h.export(T / pkg / new); print(new, len(h.faces))
            return f'package://{pkg}/{new}'
        return re.sub(r'package://(\w+)/([^"]+)', sub, m[0])
    p.write_text(re.sub(r'<collision>.*?</collision>', coll, s, flags=re.S))
