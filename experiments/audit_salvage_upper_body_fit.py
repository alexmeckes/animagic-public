"""Independent visible-head, per-hand and skeleton review of the frozen fit."""
import json
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from salvage_upper_body_fit import ROOT, OUT, BASE, FRAMES, old, components
from salvage_head_structure import Renderer, canonical, costs
from audit_neck_placement import targets


def run():
    rr = Renderer()
    ts = targets()
    report = {}
    baseline = np.load(OUT / 'baseline-mesh.npz')['verts']
    dom = rr.rig.weights.argmax(1)
    floor = float(rr.rig.verts_arm[:, 2].min())
    faces = rr.rig.faces
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    rest = np.linalg.norm(rr.rig.verts_arm[edges[:, 0]] - rr.rig.verts_arm[edges[:, 1]], axis=-1)
    edges, rest = edges[rest > 1e-5], rest[rest > 1e-5]
    sheet = Image.new('RGB', (1280, 780), 'white')
    for name, path in [('baseline', ROOT / 'experiments/out/salvage_curve_fall/candidate.npz'),
                       ('neck_only', BASE), ('coupled', OUT / 'coupled.npz')]:
        z = np.load(path)
        rows = {}
        for f in sorted(set(FRAMES + [60])):
            mask = rr.render(rr.vertices(z['R'][f], z['position'][f]), False)
            y, x = np.where(mask > 0)
            center = np.array([x.min() + x.max(), y.min() + y.max()])
            rgb = np.array(Image.open(OUT / f'source-{f:03d}.png').convert('RGB'))
            _, masks = components(rgb, 'head')
            sy, sx = np.where(masks[0])
            target = np.array([(sx.min() + sx.max()) / 2, (sy.min() + sy.max()) / 2])
            rows[f] = dict(center_error_px=float(np.linalg.norm(center - target)))
            if f in ts:
                rows[f]['normalized_structure_cost'] = float(costs(canonical(mask)[0][None], ts[f], True)[0])
        vertices = np.load(OUT / (name + '-mesh.npz'))['verts']
        stretch = np.linalg.norm(vertices[39:68, edges[:, 0]] - vertices[39:68, edges[:, 1]], axis=-1) / rest
        strain = {}
        for region, joints in [('torso', [9, 10, 11]), ('left_arm', [12, 13, 14, 15]), ('right_arm', [18, 19, 20, 21])]:
            values = stretch[:, np.isin(dom[edges], joints).any(1)]
            strain[region] = dict(p99=float(np.percentile(values, 99)), maximum=float(values.max()))
        hands = {}
        for side, joint in [('left', 15), ('right', 21)]:
            ids = dom == joint
            delta = vertices[:, ids] - baseline[:, ids]
            pen = np.maximum(0, floor - vertices[:, ids, 2]).max(1)
            base_pen = np.maximum(0, floor - baseline[:, ids, 2]).max(1)
            hands[side] = dict(
                max_surface_drift=float(np.linalg.norm(delta, axis=-1).max()),
                support_max_drift=float(np.linalg.norm(delta[50:62], axis=-1).max()),
                support_added_slide=float(np.linalg.norm(delta[50:62] - delta[50], axis=-1).max()),
                max_penetration=float(pen.max()),
                max_added_penetration=float(np.maximum(0, pen - base_pen).max()))
        report[name] = dict(frames=rows, hands=hands, edge_stretch=strain,
            fit_center_mean_px=float(np.mean([rows[f]['center_error_px'] for f in FRAMES])),
            structure_mean=float(np.mean([rows[f]['normalized_structure_cost'] for f in FRAMES])))
        if name in ['neck_only', 'coupled']:
            for col, f in enumerate([53, 60]):
                im = Image.open(OUT / f'source-{f:03d}.png').convert('RGB')
                d = ImageDraw.Draw(im)
                uv = rr.model.project(torch.tensor(z['position'][f])).numpy()
                for j, p in enumerate(rr.rig.parents):
                    if p >= 0:
                        d.line([tuple(uv[p]), tuple(uv[j])], fill='red' if j < 9 else 'lime', width=4)
                row = 0 if name == 'neck_only' else 1
                sheet.paste(im.resize((640, 360)), (col * 640, row * 390 + 30))
                ImageDraw.Draw(sheet).text((col * 640 + 8, row * 390 + 8), f'{name} | frame {f} | projected rig, depth remains inferred', fill='black')
    sheet.save(OUT / 'skeleton-overlay.jpg')
    old.save(OUT / 'independent-audit.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
