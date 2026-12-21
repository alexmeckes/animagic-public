"""Audit saved conditioning; create a framing-only candidate without GPU inference."""
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from animagic.rig import load_rig
from experiments.salvage_goofy_fall_rdmesh import OUT, CHAR, NEUTRAL, sha, dump

A = OUT / 'conditioning_audit'


def read_video(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    assert frames, path
    return frames, fps


def main():
    frames, fps = read_video(A / 'matted.mp4')
    h, w = frames[0].shape[:2]; side = min(h, w)
    x, y = round((w-side)/2), round((h-side)/2)
    tensors, measurements, boxes = [], [], []
    for i, frame in enumerate(frames):
        im = Image.fromarray(frame).crop((x, y, x+side, y+side)).resize((256, 256), Image.Resampling.LANCZOS)
        # Same PIL/cv2 conversion, center crop, LANCZOS, [-1,1] and C,T,H,W
        # operations as the retrieved loader. Numerical replay, not saved WAN latents.
        tensors.append((np.asarray(im).astype(np.float32).transpose(2, 0, 1)/255 - .5)/.5)
        mask = frame.max(2) > 24; yy, xx = np.where(mask)
        box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
        boxes.append(box)
        loss = 100 * (int(mask.sum()) - int(mask[y:y+side, x:x+side].sum())) / int(mask.sum())
        measurements.append({'frame': i, 'seconds': i/fps, 'outside_crop_pct': loss, 'bbox': box})
    tensor = np.stack([tensors[0]] + tensors, axis=1)
    np.savez_compressed(A / 'conditioning_tensor_replay.npz', video_tensor=tensor)
    assert tensor.shape == (3, 65, 256, 256) and np.array_equal(tensor[:, 0], tensor[:, 1])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(A/'matted.mp4'), '-vf',
        f'crop={side}:{side}:{x}:{y},scale=256:256:flags=lanczos', '-an', '-c:v', 'libx264',
        '-crf', '12', str(A/'model_input_preview.mp4')], check=True)
    # Fixed framing over the entire clip; preserve motion relative to the frame.
    # This candidate is not used by the completed run and has no inference result.
    boxes = np.asarray(boxes)
    union = np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)]
    size = int(np.ceil(max(union[2]-union[0], union[3]-union[1]) * 1.06 / 2) * 2)
    cx, cy = (union[0]+union[2])/2, h/2
    left = int(round(cx-size/2)); top = int(round(cy-size/2))
    # This frozen case fits width; vertically pad when the square exceeds 720.
    assert 0 <= left and left+size <= w and top <= 0 and top+size >= h
    vf = f'crop={size}:{h}:{left}:0,pad={size}:{size}:0:{-top}:black'
    candidate = A/'square_framing_candidate.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(A/'matted.mp4'), '-vf', vf,
        '-an', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', str(candidate)], check=True)
    assert union[0] >= left and union[2] <= left+size and union[1] >= top and union[3] <= top+size
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    sheet = Image.new('RGB', (1024, 924), '#19202a'); draw = ImageDraw.Draw(sheet)
    samples = [0, 13, 24, 31, 45, 63]
    for n, i in enumerate(samples):
        col, row = n%2, n//2
        original = Image.fromarray(frames[i]); cropped = original.crop((x,y,x+side,y+side)).resize((256,256), Image.Resampling.LANCZOS)
        fixed = original.crop((left,top,left+size,top+size)).resize((256,256), Image.Resampling.LANCZOS)
        sheet.paste(cropped, (col*512,row*308+48));sheet.paste(fixed,(col*512+256,row*308+48))
        draw.text((col*512+8,row*308+3),f'{i/fps:.2f}s: model crop / proposed fixed framing',font=font,fill='white')
        draw.text((col*512+8,row*308+25),f'Current crop loses {measurements[i]["outside_crop_pct"]:.2f}% foreground',font=font,fill='white')
    sheet.save(A/'crop_comparison.jpg')
    rig = load_rig(CHAR/'rig/rig_data.npz'); imported = np.load(A/'imported_mesh.npz')
    v = imported['vertices']; dist, idx = cKDTree(rig.verts_world).query(v)
    assert dist.max() < rig.diag*1e-5
    reverse = cKDTree(v).query(rig.verts_world)[0]
    assert reverse.max() < rig.diag*1e-5
    camera = json.loads((CHAR/'rig/turnaround/cameras.json').read_text())['cameras']['side_high']
    back = np.array(camera['matrix_world'])[:3,2]
    matrix = np.array(camera['matrix_world'])[:3,:3]
    assert np.linalg.det(matrix) > 0.999
    import_center = v.mean(0); unique = np.unique(v,axis=0); center=unique.mean(0)
    scale = max(.1, float(np.abs(unique-center).max()))
    restored = (unique-center)/scale*scale+center
    audit = {
        'status': 'investigation complete; no new inference',
        'hashes': {str(p):sha(p) for p in [A/'matted.mp4', A/'mesh_sent.glb', OUT/'input_64.mp4', A/'remote_data_utils.py', A/'remote_render.py', A/'remote_matte.py', Path(__file__)]},
        'video': {'frames':len(frames),'fps':fps,'dimensions':[w,h], 'tensor_shape':list(tensor.shape),
            'prepend_duplicate_first':True,'source_interval_seconds':len(frames)/fps,
            'tensor_scope':'Local preprocessing replay; actual WAN latents were not retained. Preview is a re-encoded visualization.',
            'crop':[x,y,side,side], 'foreground_proxy':'max RGB >24; not an anatomical segmentation',
            'max_lost_foreground_pct':max(m['outside_crop_pct'] for m in measurements), 'per_frame':measurements},
        'candidate':{'path':str(candidate),'sha256':sha(candidate),'crop_xywh':[left,top,size,size],
            'foreground_bbox_union':union.tolist(),'whole_clip_fixed_crop':True,'inference_run':False,
            'scope':'Framing-only candidate; same saved matte and timing. All thresholded foreground fits. Does not establish a fix for the failed action.'},
        'orientation':{'sent_mesh_identical':sha(A/'mesh_sent.glb')==sha(NEUTRAL),
            'local_import_max_error':float(dist.max()),'reverse_max_error':float(reverse.max()),
            'center_scale_inverse_error':float(np.abs(restored-unique).max()),
            'mesh_up':'Blender +Z','declared_character_front':[0,-1,0],
            'camera_back_vector':back.tolist(),'camera_azimuth_relative_to_minus_y_deg':float(np.degrees(np.arctan2(back[0],-back[1]))),
            'camera_elevation_deg':float(np.degrees(np.arcsin(back[2]))),
            'camera_matrix_determinant':float(np.linalg.det(matrix)),
            'camera_passed_to_inference':False,'no_jump':True,
            'conclusion':'No demonstrated upload, import, axis-flip or center/scale inversion bug. Side/elevated view is uncalibrated model input; a fixed front-view requirement is not established by released code.'},
        'conditioning':{'mesh_texture_used_by_motion_network':False,'mesh_inputs':'positions and faces after identical-vertex merging',
            'video_texture_used':True,'concept_text_passed_to_motion_model':False,
            'text_context':'null in v2l_sample; the concept was used to generate the source video, not direct R-DMesh text guidance',
            'tracking_colors':'Visible in video features. Potential distribution shift, not an established cause.'},
        'pod':json.loads((A/'pod_final.json').read_text())}
    dump(A/'audit.json',audit)
    print(json.dumps({k:audit[k] for k in ['status','orientation','conditioning','pod']},indent=2))


if __name__ == '__main__':
    main()
