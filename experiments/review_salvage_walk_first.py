"""Frozen walking candidate: source/mesh review and explicit per-foot diagnostics."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_walk_first import OUT, CHAR
from experiments.salvage_goofy_fall import dump, sha


def audit():
    stages = json.loads((OUT/'stages.json').read_text())
    z = np.load(stages['decode']['motion'])
    rig = load_rig(CHAR/'rig/rig_data.npz')
    fps = float(z['fps'])
    coeff = rig.weights[:, :, None] * (rig.verts_arm[:, None] - rig.heads[None])
    verts = np.einsum('tjab,njb->tna', z['R'], coeff) + np.einsum('nj,tja->tna', rig.weights, z['position'])
    np.savez_compressed(OUT/'mesh.npz', verts=verts, faces=rig.faces)
    floor = float(rig.verts_arm[:, 2].min())
    dom = rig.weights.argmax(1)
    feet = {}
    for name, ids in [('left', [3, 4]), ('right', [7, 8])]:
        v = verts[:, np.isin(dom, ids)]
        bottom = v[:, :, 2].min(1) - floor
        speed = np.linalg.norm(np.diff(v, axis=0) * fps, axis=-1)
        feet[name] = dict(minimum_surface_height=float(bottom.min()), maximum_surface_height=float(bottom.max()),
            penetration_max=float(np.maximum(0, -bottom).max()),
            near_floor_frames_under_005=np.flatnonzero(abs(bottom) <= .005).tolist(),
            surface_speed_max=float(speed.max()), surface_height_per_frame=bottom.tolist())
    # Rest-relative body axes; yaw changes are not silently relabeled as forward pitch.
    lateral = rig.heads[1] - rig.heads[5]; lateral[2] = 0; lateral /= np.linalg.norm(lateral)
    forward = (rig.heads[4]-rig.heads[3]) + (rig.heads[8]-rig.heads[7]); forward[2]=0; forward /= np.linalg.norm(forward)
    axis = z['position'][:, 17] - z['position'][:, 0]
    lateral_tilt = np.degrees(np.arctan2(axis @ lateral, axis[:, 2]))
    forward_tilt = np.degrees(np.arctan2(axis @ forward, axis[:, 2]))
    restlength = np.linalg.norm(rig.heads[1:] - rig.heads[np.array(rig.parents[1:])], axis=-1)
    inferred = z['inferred_position']
    ratio = np.linalg.norm(inferred[:, 1:] - inferred[:, np.array(rig.parents[1:])], axis=-1) / restlength
    faces = rig.faces
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    rest = np.linalg.norm(rig.verts_arm[edges[:, 0]]-rig.verts_arm[edges[:, 1]], axis=-1)
    edges, rest = edges[rest > 1e-5], rest[rest > 1e-5]
    stretch = np.linalg.norm(verts[:, edges[:, 0]]-verts[:, edges[:, 1]], axis=-1)/rest
    strain = {}
    for name, ids in [('left_leg', [1,2,3,4]), ('right_leg', [5,6,7,8]), ('torso', [9,10,11]), ('arms', [12,13,14,15,18,19,20,21])]:
        x = stretch[:, np.isin(dom[edges], ids).any(1)]
        strain[name] = dict(p99=float(np.percentile(x,99)), maximum=float(x.max()))
    boneerror = float(abs(np.linalg.norm(z['position'][:,1:]-z['position'][:,np.array(rig.parents[1:])],axis=-1)-restlength).max())
    report = dict(fps=fps, frames=len(verts), feet=feet, edge_stretch=strain,
        head_to_hip_rest_heading_tilt_deg=dict(lateral_mean=float(lateral_tilt.mean()), lateral_abs_max=float(abs(lateral_tilt).max()), forward_mean=float(forward_tilt.mean()), forward_abs_max=float(abs(forward_tilt).max())),
        inferred_segment_length_ratios=dict(minimum=float(ratio.min()),maximum=float(ratio.max())),
        root_travel=float(np.linalg.norm(np.ptp(z['position'][:,0],axis=0))),
        bone_length_max_error=boneerror,
        limitations=['Floor is the rest-mesh bottom, not recovered from video.', 'Root is fixed by this decoder. No treadmill belt velocity was estimated; surface speed is not a no-slip metric.', 'Dominant-weight foot regions and .005 near-floor distance are diagnostic conventions, not contact truth.', 'Body tilt uses the declared rest heading; no orientation acceptance threshold.', 'Edge regions overlap at seams. Ratios measure existing binding on predicted motion, not a causal skin diagnosis.'])
    assert boneerror < 1e-10 and np.isfinite(verts).all()
    dump(OUT/'metrics.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['feet','limitations']},indent=2))
    print('Feet:',{k:{a:b for a,b in v.items() if a not in ['surface_height_per_frame','near_floor_frames_under_005']} for k,v in feet.items()})


def package():
    stages = json.loads((OUT/'stages.json').read_text())
    conditioning = json.loads(Path(stages['inputs']['conditioning']).read_text())
    fps = conditioning['fps']
    cap = cv2.VideoCapture(str(OUT/'reference.mp4'));source=[]
    while True:
        ok, bgr = cap.read()
        if not ok: break
        source.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    for name in ['comparison','other-view']:
        folder = OUT/name; folder.mkdir(exist_ok=True)
        phases=[]
        for t, index in enumerate(conditioning['selected_indices']):
            side=Image.open(OUT/f'mesh_frames/walk_side/{t:04d}.png')
            images=[('AI walking source',source[index]),('Automatic reconstruction',side)] if name=='comparison' else [('Source-camera mesh',side),('Alternate view: inferred depth',Image.open(OUT/f'mesh_frames/walk_orthogonal/{t:04d}.png'))]
            canvas=Image.new('RGB',(1280,400),'white');d=ImageDraw.Draw(canvas)
            for col,(label,im) in enumerate(images):
                canvas.paste(im.resize((640,360)),(640*col,30));d.text((640*col+8,8),f'{label} | {t/fps:.2f}s',fill='black')
            canvas.save(folder/f'{t:04d}.png')
            if t in [0,18,36,54]:phases.append(canvas.resize((960,300)))
        sheet=Image.new('RGB',(960,1200),'white')
        for row,im in enumerate(phases):sheet.paste(im,(0,row*300))
        sheet.save(OUT/(name+'-phases.jpg'))
        for suffix,rate in [('',fps),('-slow',fps/2)]:
            subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/(name+suffix+'.mp4'))],check=True)


if __name__ == '__main__':
    audit() if sys.argv[1]=='audit' else package()
