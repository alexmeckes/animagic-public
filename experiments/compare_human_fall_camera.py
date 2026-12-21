"""Measure the frozen camera intervention and assemble matched-view playback."""
from pathlib import Path
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/out/sam_body4d/human-fall'
CASE = BASE.with_name('human-fall-camera')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    frames = sorted((path / 'output/raw/1').glob('*.npz'))
    assert [int(p.stem) for p in frames] == list(range(144))
    data = [dict(np.load(p)) for p in frames]
    assert all(np.isfinite(v).all() for row in data for v in row.values())
    keys = np.stack([d['pred_keypoints_3d'] for d in data])
    camera = np.stack([d['pred_cam_t'] for d in data])
    relative = keys - keys[:, [9, 10]].mean(1)[:, None]
    return dict(keys=keys, camera=camera, relative=relative,
                projected=np.stack([d['pred_keypoints_2d'] for d in data]),
                focal=np.array([d['focal_length'] for d in data]).reshape(-1))


def stats(x):
    return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)))


def silhouette_checks(baseline=None, candidate=None):
    """Compare camera-projected body masks to SAM masks, not 3D ground truth."""
    baseline = baseline or BASE
    candidate = candidate or CASE
    faces = np.load(baseline/'output/faces.npy')
    assert np.array_equal(faces,np.load(candidate/'output/faces.npy'))
    rows = []
    for i in [0,24,32,48,56,62,63,64,68,80,96,120,143]:
        row = dict(frame=i)
        for name,path in [('baseline',baseline),('candidate',candidate)]:
            raw = np.load(path/'output/raw/1'/f'{i:08d}.npz')
            joints = raw['pred_keypoints_3d'] + raw['pred_cam_t']
            projected = joints[:,:2]/joints[:,2:]*raw['focal_length']+[640,360]
            assert np.linalg.norm(projected-raw['pred_keypoints_2d'],axis=-1).max()<.01
            vertices = raw['pred_vertices']+raw['pred_cam_t']
            assert vertices[:,2].min()>0
            pixels = np.round(vertices[:,:2]/vertices[:,2:]*raw['focal_length']+[640,360]).astype(np.int32)
            silhouette = np.zeros((720,1280),dtype=np.uint8)
            for triangle in pixels[faces]:cv2.fillConvexPoly(silhouette,triangle,1)
            mask = cv2.imread(str(path/'output/masks'/f'{i:08d}.png'),0)>0
            row[name] = float(np.logical_and(silhouette,mask).sum()/np.logical_or(silhouette,mask).sum())
        rows.append(row)
    return dict(samples=rows,baseline_mean=float(np.mean([r['baseline'] for r in rows])),
                candidate_mean=float(np.mean([r['candidate'] for r in rows])),
                limits='Rasterized body-mask overlap with SAM segmentation. Clothing, fingers and segmentation errors affect overlap; it cannot validate hidden depth or contacts.')


def main():
    assert digest(BASE/'input.mp4') == digest(CASE/'input.mp4')
    assert digest(BASE/'executed/config.yaml') == digest(CASE/'executed/config.yaml')
    for name, expected in json.loads((BASE/'raw-manifest.json').read_text()).items():
        assert digest(BASE/name) == expected, 'Baseline raw artifact changed.'
    old_started=json.loads((BASE/'output/started.json').read_text())
    new_started=json.loads((CASE/'output/started.json').read_text())
    for key in ['source_revision','fps','frames','seed','batch_size','subject_prompt']:
        assert old_started[key] == new_started[key], key
    old, new = load(BASE), load(CASE)
    boundaries = [32, 64, 96, 128]
    old_step = np.linalg.norm(np.diff(old['camera'], axis=0), axis=-1)
    new_step = np.linalg.norm(np.diff(new['camera'], axis=0), axis=-1)
    boundary_rows = [dict(frame=i, seconds=i/24, baseline=float(old_step[i-1]),
                          candidate=float(new_step[i-1]),
                          reduction_fraction=float(1-new_step[i-1]/old_step[i-1])) for i in boundaries]
    masks_equal = all(digest(BASE/'output/masks'/f'{i:08d}.png') ==
                      digest(CASE/'output/masks'/f'{i:08d}.png') for i in range(144))
    assert np.ptp(new['focal']) < 0.001, 'The supplied camera did not stay fixed.'
    camera_record = json.loads((CASE/'output/clip-camera.json').read_text())
    batches = json.loads((CASE/'output/camera-batches.json').read_text())
    assert [i for batch in batches for i in batch['frames']] == list(range(144))
    assert all(batch['intrinsics'] == camera_record['intrinsics'] for batch in batches)
    assert abs(new['focal'][0] - camera_record['intrinsics'][0][0][0]) < 0.001
    metric_target = new_step[63] <= .3*old_step[63] and new_step.max() < old_step.max()
    report = dict(source_sha256=digest(CASE/'input.mp4'), frames=144, fps=24,
                  focal_pixels=dict(baseline_range=[float(old['focal'].min()),float(old['focal'].max())],
                                    candidate=float(new['focal'][0])),
                  masks_byte_identical=masks_equal, boundaries=boundary_rows,
                  camera_translation_step=dict(baseline=stats(old_step), candidate=stats(new_step),
                      candidate_max_destination_frame=int(np.argmax(new_step)+1)),
                  root_relative_joint_step=dict(baseline=stats(np.linalg.norm(np.diff(old['relative'],axis=0),axis=-1)),
                      candidate=stats(np.linalg.norm(np.diff(new['relative'],axis=0),axis=-1))),
                  first_batch_change=dict(camera_max=float(np.abs(new['camera'][:32]-old['camera'][:32]).max()),
                      joints_max=float(np.abs(new['keys'][:32]-old['keys'][:32]).max())),
                  intervention_change=dict(root_relative_joints=stats(np.linalg.norm(new['relative']-old['relative'],axis=-1)),
                      projected_joints_pixels=stats(np.linalg.norm(new['projected']-old['projected'],axis=-1))),
                  declared_camera_metric_target_passed=bool(metric_target),
                  projected_silhouette_iou=silhouette_checks(),
                  limits='Model units and camera-space estimates. Change from baseline is not 3D accuracy or source fidelity. No calibrated gravity, floor, target transfer or skin qualification.')
    (CASE/'camera-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

    font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 18)
    folder = CASE/'output/before-after-frames'; folder.mkdir(exist_ok=True)
    chosen = [0, 32, 48, 63, 64, 68, 84, 143]
    sheet = Image.new('RGB', (1152, len(chosen)*480), '#202733')
    for i in range(144):
        frame = Image.new('RGB', (1536, 640), '#202733'); draw = ImageDraw.Draw(frame)
        source = Image.open(CASE/'source-frames'/f'{i:04d}.jpg')
        for row, view in enumerate(['camera_side', 'orthogonal']):
            panels = [source, Image.open(BASE/'output'/view/f'{i:04d}.png'),
                      Image.open(CASE/'output'/view/f'{i:04d}.png')]
            titles = [f'Source | frame {i} | {i/24:.2f}s', f'Before - {view.replace("_", " ")}',
                      f'One camera - {view.replace("_", " ")}']
            for col, (panel, title) in enumerate(zip(panels, titles)):
                frame.paste(panel.resize((512, 288), Image.Resampling.LANCZOS), (col*512, row*320+32))
                draw.text((col*512+8, row*320+6), title, font=font, fill='white')
        frame.save(folder/f'{i:04d}.png')
        if i in chosen:
            sheet.paste(frame.resize((1152,480),Image.Resampling.LANCZOS), (0,chosen.index(i)*480))
    sheet.save(CASE/'output/before-after.jpg', quality=94)
    subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),
                    '-c:v','libx264','-pix_fmt','yuv420p',str(CASE/'output/before-after.mp4')],check=True)


if __name__ == '__main__':
    main()
