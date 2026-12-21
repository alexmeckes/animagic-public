"""Raw camera-axis human walk comparison; no fitted alignment or pose cleanup."""
from pathlib import Path
import json, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from human_mocap_walk import OUT, SOURCE, sha, save

SHORT = ['Hips', 'Neck', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase']
PARENTS = np.array([-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15])

def stats(x):
    return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)))

def directions(x, segments):
    v = np.stack([x[:, b] - x[:, a] for a, b in segments], axis=1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)

def main():
    protocol = json.loads((OUT / 'protocol.json').read_text()); fps = protocol['fps']
    z = np.load(OUT / 'rig_input.npz'); pred = np.load(OUT / 'raw_prediction.npz')
    neutral = np.load(OUT / 'neutral_control.npz'); reference = np.load(OUT / 'reference-rig.npz')
    names = z['names'].tolist(); ids = [names.index('mixamorig:' + n) for n in SHORT]
    height = float(reference['mesh_height']); scale = float(z['scale'])
    pose = pred['position'][:, ids] * scale / height
    learned = pred['fk'][:, ids] * scale / height
    # This is the ONLY stage that reads SAM's recovered 3D body.
    files = sorted((SOURCE / 'output/raw/1').glob('*.npz'))
    raws = [np.load(f) for f in files]
    assert len(raws) == len(pose) == protocol['frames']
    K = np.stack([r['pred_keypoints_3d'] for r in raws])
    sam = np.zeros_like(pose)
    sam[:, 0] = K[:, [9, 10]].mean(1); sam[:, 1] = K[:, 69]; sam[:, 2] = K[:, [3, 4]].mean(1)
    for dest, src in {3:5, 4:7, 5:62, 6:6, 7:8, 8:41, 9:9, 10:11, 11:13, 13:10, 14:12, 15:14}.items():
        sam[:, dest] = K[:, src]
    sam[:, 12] = K[:, [15, 16]].mean(1); sam[:, 16] = K[:, [18, 19]].mean(1)
    sam_height = float(np.median([np.ptp(r['pred_vertices'][:, 1]) for r in raws[:16]]))
    sam = (sam - sam[:, :1]) * np.array([1, -1, -1]) / sam_height
    # Model positions are supposed to have fixed root; report any error before
    # presentation-centering. No orientation fit or per-frame scale adjustment.
    root_drift = stats(np.linalg.norm(pose[:, 0], axis=-1))
    pose -= pose[:, :1]; learned -= learned[:, :1]
    rest = z['rest']
    lengths = np.linalg.norm(rest[1:] - rest[z['parents'][1:]], axis=-1)
    ratios = np.linalg.norm(pred['position'][:, 1:] - pred['position'][:, z['parents'][1:]], axis=-1) / lengths
    body_segments = [(3,4), (4,5), (6,7), (7,8), (9,10), (10,11), (13,14), (14,15)]
    body_joints = [ids[b] for a,b in body_segments]
    pose_dir, learned_dir, sam_dir = [directions(x, body_segments) for x in [pose, learned, sam]]
    angle = lambda a,b: np.degrees(np.arccos(np.clip((a*b).sum(-1), -1, 1)))
    measures = {}
    for label, data in [('mocap_joints', pose), ('mocap_rotations', learned), ('sam', sam)]:
        torso = (data[:, 3] + data[:, 6]) / 2 - data[:, 0]
        tilt = np.degrees(np.arccos(np.clip(torso[:, 1] / np.linalg.norm(torso, axis=-1), -1, 1)))
        foot = data[:, 11] - data[:, 15]
        measures[label] = dict(torso_tilt_from_assumed_camera_up_deg=stats(tilt),
            normalized_joint_step=stats(np.linalg.norm(np.diff(data, axis=0), axis=-1)),
            steady_left_right_ankle_x_span=float(np.ptp(foot[64:, 0])),
            steady_left_right_ankle_x_sign_crossings=int(np.count_nonzero(np.diff(np.sign(foot[64:, 0])))))
    report = dict(frames=len(pose), fps=fps, joint_count=len(names), body_display_joints=SHORT,
        source_sha256=sha(SOURCE / 'input.mp4'), raw_root_distance_in_height_units=root_drift,
        mocap_reference_mesh_height=height, sam_opening_median_mesh_height=sam_height,
        raw_body_bone_length_relative_error=stats(abs(ratios[:, np.array(body_joints)-1]-1)),
        raw_all_bone_length_relative_error=stats(abs(ratios-1)),
        exact_fk_max_bone_length_error=float(abs(np.linalg.norm(pred['fk'][:, 1:] - pred['fk'][:, z['parents'][1:]], axis=-1)-lengths).max()),
        pose_vs_rotation_body_joint_distance_height_units=stats(np.linalg.norm(pose-learned, axis=-1)),
        neutral_body_joint_mean_error_height_units=float(np.linalg.norm(neutral['position'][:, ids]-z['ref'][ids], axis=-1).mean()*scale/height),
        neutral_rotation_body_mean_error_height_units=float(np.linalg.norm(neutral['fk'][:, ids]-z['ref'][ids], axis=-1).mean()*scale/height),
        motion=measures,
        sam_comparison=dict(not_ground_truth=True, pose_segment_direction_deg=stats(angle(pose_dir,sam_dir)), rotation_segment_direction_deg=stats(angle(learned_dir,sam_dir)),
            per_segment={SHORT[b]:dict(pose_mean_deg=float(angle(pose_dir,sam_dir)[:,i].mean()), rotation_mean_deg=float(angle(learned_dir,sam_dir)[:,i].mean())) for i,(a,b) in enumerate(body_segments)}),
        limits='Each body scaled by its own fixed opening/reference mesh height; root centered, original camera axes. No alignment fit, cleanup, time warp, floor solve or target transfer. SAM is inferred comparison, not measured 3D truth. Crossing count is gait diagnostic, not foot contact.')
    save('metrics.json', report)
    np.savez_compressed(OUT / 'review-poses.npz', pose=pose, learned=learned, sam=sam, fps=fps, names=SHORT, parents=PARENTS)
    W,H=360,410
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    def skeleton(points,title,other=False):
        im=Image.new('RGB',(W,H),(231,237,244));draw=ImageDraw.Draw(im)
        draw.text((12,10),title,font=font,fill=(20,30,45))
        draw.text((12,36),'Inferred other view' if other else 'Original camera axes / root fixed',font=small,fill=(60,70,85))
        q=points[:,[2,1,0]].copy() if other else points.copy()
        if other:q[:,0]*=-1
        xy=q[:,:2]*[305,-305]+[W/2,230]
        draw.line((0,230,W,230),fill=(207,214,222));draw.line((W/2,62,W/2,H),fill=(207,214,222))
        for j in np.argsort(q[:,2]):
            p=PARENTS[j];color=(29,125,209) if SHORT[j].startswith('Left') else (222,123,32) if SHORT[j].startswith('Right') else (66,76,97)
            if p>=0:draw.line([tuple(xy[p]),tuple(xy[j])],fill=color,width=6)
            x,y=xy[j];draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
        return im
    frames=OUT/'comparison-frames';frames.mkdir(exist_ok=True)
    for i in range(len(pose)):
        canvas=Image.new('RGB',(W*4,H*2+44),'white');draw=ImageDraw.Draw(canvas)
        source=Image.open(OUT/'crops'/f'{i:04d}.png').resize((W,W))
        canvas.paste(source,(0,50));draw.text((12,10),f'Source walk / {i/fps:.2f}s',font=font,fill=(20,30,45))
        for col,(data,title) in enumerate([(pose,'MoCap: predicted joints'),(learned,'MoCap: learned rotations'),(sam,'SAM comparison')],1):
            canvas.paste(skeleton(data[i],title),(W*col,0))
            canvas.paste(skeleton(data[i],title,True),(W*col,H))
        thumb=Image.open(OUT/'reference_crop.png').resize((W,W));canvas.paste(thumb,(0,H+50))
        draw.text((12,H+10),'Independent human rest reference',font=font,fill=(20,30,45))
        draw.text((12,H*2+10),'Blue = left / orange = right. Raw motion; fixed size per body. SAM is not ground truth. No target transfer.',font=font,fill=(20,30,45))
        canvas.save(frames/f'{i:04d}.png')
    for suffix,rate in [('',fps),('-slow',fps/2)]:
        subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(rate),'-i',str(frames/'%04d.png'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(OUT/f'comparison{suffix}.mp4')],check=True)
    ids_sheet=[0,24,48,72,96,120,144]
    sheet=Image.new('RGB',(W*4,(H*2+44)*len(ids_sheet)))
    for k,i in enumerate(ids_sheet):sheet.paste(Image.open(frames/f'{i:04d}.png'),(0,k*(H*2+44)))
    sheet.save(OUT/'comparison-sheet.jpg',quality=92)
    save('review-provenance.json',dict(script=sha(Path(__file__)),protocol=sha(OUT/'protocol.json'),raw_prediction=sha(OUT/'raw_prediction.npz'),neutral_control=sha(OUT/'neutral_control.npz'),sam_raw_manifest=sha(SOURCE/'raw-manifest.json'),metrics=sha(OUT/'metrics.json'),comparison_video=sha(OUT/'comparison.mp4')))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
