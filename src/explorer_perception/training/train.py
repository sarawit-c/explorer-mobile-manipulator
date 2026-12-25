#!/usr/bin/env python3
"""Fine-tune Faster R-CNN (MobileNetV3-FPN, COCO weights, BSD licence) on the captured images; export ONNX.

  .venv/bin/python src/explorer_perception/training/train.py --epochs 12
Writes models/detector.onnx and models/metrics.json (AP50 per class on a site the model never saw).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights as W
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import v2 as T
from torchvision.transforms.functional import pil_to_tensor

NAMES = ['sample_container', 'plastic_bottle', 'soda_can', 'traffic_cone', 'wooden_crate', 'rock', 'tree']
WS = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'models'


class Data(Dataset):
    def __init__(self, d, train):
        self.items = [(d / a['file'], a['boxes']) for f in sorted(d.glob('*.json')) for a in json.load(open(f))]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, b = self.items[i]
        x = pil_to_tensor(Image.open(f))
        b = np.array(b, np.float32).reshape(-1, 5)
        # skip labels too small to recognise (they still sit in the image as background)
        b = b[((b[:, 2] - b[:, 0]) >= 6) & ((b[:, 3] - b[:, 1]) >= 8)]
        if self.train:
            if np.random.rand() < 0.5:
                x = x.flip(-1)
                b[:, [0, 2]] = x.shape[-1] - b[:, [2, 0]]
        return x, dict(boxes=torch.tensor(b[:, :4]), labels=torch.tensor(b[:, 4]).long())


COLOR = T.ColorJitter(0.35, 0.35, 0.35, 0.03)


def prepare(x, dev, train):
    """uint8 image -> float on the GPU, with colour, blur and noise augmentation when training."""
    x = x.to(dev, non_blocking=True).float() / 255
    if train:
        x = COLOR(x)
        if np.random.rand() < 0.3:
            x = T.functional.gaussian_blur(x, 3, float(np.random.uniform(0.3, 1.2)))
        x = (x + torch.randn_like(x) * float(np.random.uniform(0, 0.02))).clamp(0, 1)
    return x


def build():
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=W.DEFAULT, min_size=800, max_size=1280, box_detections_per_img=60)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, len(NAMES) + 1)
    # same number of anchors per location as the pretrained RPN head, shifted to smaller objects
    m.rpn.anchor_generator = AnchorGenerator(((12, 24, 48, 112, 256),) * 3, ((0.5, 1.0, 2.0),) * 3)
    return m


@torch.no_grad()
def evaluate(m, dl, dev):
    m.eval()
    rec = {c: [] for c in range(1, 8)}
    npos = {c: 0 for c in range(1, 8)}
    conf = {c: [0, 0] for c in range(1, 8)}
    for xs, ts in dl:
        for p, t in zip(m([prepare(x, dev, False) for x in xs]), ts):
            p = {k: v.cpu() for k, v in p.items()}
            for c in range(1, 8):
                g, k = t['boxes'][t['labels'] == c], p['labels'] == c
                npos[c] += len(g)
                used = torch.zeros(len(g), dtype=bool)
                for b, s in sorted(zip(p['boxes'][k], p['scores'][k]), key=lambda q: -q[1]):
                    ok = False
                    if len(g):
                        i = box_iou(b[None], g)[0]
                        i[used] = 0
                        if i.max() >= 0.5:
                            used[i.argmax()] = ok = True
                    rec[c].append((float(s), ok))
    r = {}
    for c in range(1, 8):
        q = sorted(rec[c], reverse=True)
        tp = np.cumsum([o for _, o in q]) if q else np.zeros(1)
        rc, pr = tp / max(npos[c], 1), tp / np.arange(1, len(tp) + 1)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        n7 = [o for s, o in q if s >= 0.7]
        r[NAMES[c - 1]] = dict(ap50=round(float(np.sum(np.diff(np.r_[0, rc]) * pr)), 3), precision_at_0_7=round(sum(n7) / max(len(n7), 1), 3), recall_at_0_7=round(sum(n7) / max(npos[c], 1), 3), n=npos[c])
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--bs', type=int, default=6)
    p.add_argument('--export-only', action='store_true')
    a = p.parse_args()
    if a.export_only:
        m = build()
        m.load_state_dict(torch.load(WS / 'data/detector.pt', weights_only=True))
        return export(m, DataLoader(Data(WS / 'data/val', False), 1, collate_fn=lambda b: tuple(zip(*b))))
    torch.manual_seed(0)
    np.random.seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    col = lambda b: tuple(zip(*b))
    tr = DataLoader(Data(WS / 'data/train', True), a.bs, shuffle=True, num_workers=5, collate_fn=col, drop_last=True, persistent_workers=True)
    va = DataLoader(Data(WS / 'data/val', False), 4, num_workers=3, collate_fn=col)
    m = build().to(dev)
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=a.epochs * len(tr), pct_start=0.15)
    sc = torch.amp.GradScaler(dev)
    t0 = time.time()
    for e in range(a.epochs):
        m.train()
        tot = 0
        for xs, ts in tr:
            with torch.autocast(dev, dtype=torch.float16):
                L = sum(m([prepare(x, dev, True) for x in xs], [{k: v.to(dev) for k, v in t.items()} for t in ts]).values())
            opt.zero_grad()
            sc.scale(L).backward()
            sc.step(opt)
            sc.update()
            sch.step()
            tot += L.item()
        print(f'epoch {e+1}/{a.epochs} loss {tot/len(tr):.3f} {time.time()-t0:.0f}s', flush=True)
    r = evaluate(m, va, dev)
    for k, v in r.items():
        print(k, v, flush=True)
    OUT.mkdir(exist_ok=True)
    json.dump(dict(classes=NAMES, val_site=105, train_images=len(tr.dataset), val_images=len(va.dataset), synthetic_only=True, per_class=r), open(OUT / 'metrics.json', 'w'), indent=1)
    torch.save(m.state_dict(), WS / 'data/detector.pt')
    export(m, va)


def export(m, va):
    m = m.cpu().eval()
    m.rpn.score_thresh = 0.0          # bare ground can give zero proposals, which the exported Reshape cannot handle
    x = [prepare(next(iter(va))[0][0], 'cpu', False)]
    torch.onnx.export(m, (x,), str(OUT / 'detector.onnx'), opset_version=17, input_names=['image'], output_names=['boxes', 'labels', 'scores'], dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(str(OUT / 'detector.onnx'), providers=['CPUExecutionProvider'])
    t = time.time()
    for _ in range(5):
        o = s.run(None, {'image': x[0].numpy()})
    print(f'onnx ok, {(time.time()-t)/5*1000:.0f} ms/frame on CPU,', len(o[0]), 'boxes; torch gives', len(m(x)[0]['boxes']), flush=True)


if __name__ == '__main__':
    main()
