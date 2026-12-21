"""One controlled fixed-crop ablation; all saved masks and model inputs retained."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,argparse,shutil
import numpy as np
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic import mocap
from animagic.rig import load_rig
from animagic.mocap_review import skeleton_preview
from raccoon_mocap_walk import CONFIG,RIG,VIDEO
from transfer_sam_salvage import skin
BASE=ROOT/'experiments/out/raccoon_mocap_walk';OUT=ROOT/'experiments/out/raccoon_mocap_stable_crop'
def save(n,x):mocap.write_json(OUT/n,x)
def folder(n):p=OUT/n;p.mkdir(exist_ok=False);return p
def prepare():
    OUT.mkdir(exist_ok=False);c=folder('crops');old=json.loads((BASE/'inputs/conditioning.json').read_text());boxes=np.array(old['boxes']);x0,y0=boxes[:,:2].min(0);x1,y1=boxes[:,2:4].max(0);w,h=int(x1-x0),int(y1-y0)
    px=int(w*.1) if w>h else int(int(h*.1)+(h-w)/2);py=int(int(w*.1)+(w-h)/2) if w>h else int(h*.1)
    inputs=[BASE/'geometric/motion.npz',BASE/'predict/raw_prediction.npz',BASE/'inputs/rig_input.npz',BASE/'inputs/reference_crop.png',BASE/'semantic-rig-input.npz',BASE/'features/joint_t5.npy',BASE/'features/image_features.npz',RIG,VIDEO,Path(__file__),Path(mocap.__file__),ROOT/'animagic/remote/mocapanything_worker.py',CONFIG.models/'weights/video2pos2rot_epoch60.pt']
    inputs+=sorted((BASE/'inputs/frames').glob('*.png'))+sorted((BASE/'inputs/masks').glob('*.png'))
    save('protocol.json',dict(date='2026-09-15',path='Nonhuman video reconstruction; before-inference crop ablation',hypothesis='Per-frame foreground bounds introduce artificial scale/translation changes that contribute to paw jitter. Replace only the video crop with a fixed full-clip union plus the same padding rule.',budget='One full 192-frame inference. No memory/window/decoder/smoothing changes. No new segmentation, source, rig or reference.',fixed_box=[int(x0),int(y0),int(x1),int(y1),px,py],reference='Original tight reference crop and its exact feature tensor retained; fixed video framing may alter video/reference apparent scale.',services='Local float32 MPS DINO/T5 feature computation and MoCapAnything inference; reused BRIA masks; no remote GPU or SkinTokens',gates=dict(mean_paw_jerk_p95_ratio_max=.90,individual_paw_jerk_p95_ratio_max=1.05,walk_range_ratio_bounds=[.9,1.1],visual='No new obvious pose collapse or gait loss; metric pass alone is insufficient'),unknowns='No 3D motion truth, floor, support labels or calibrated video camera. Fixed union trades crop movement for potentially smaller animal image scale.',hashes={str(p.relative_to(ROOT)):mocap.sha(p) for p in inputs}))
    for i in range(192):
        rgb=np.array(Image.open(BASE/'inputs/frames'/f'{i:04d}.png').convert('RGB'));mask=np.array(Image.open(BASE/'inputs/masks'/f'{i:04d}.png'))
        assert not mask[:y0].any() and not mask[y1:].any() and not mask[:,:x0].any() and not mask[:,x1:].any()
        a=mask.astype(np.float32)[...,None]/255;comp=np.clip(rgb*a+255*(1-a),0,255).astype('uint8')
        ImageOps.expand(Image.fromarray(comp[y0:y1,x0:x1]),(px,py,px,py),fill='white').save(c/f'{i:04d}.png')
    widths=boxes[:,2]-boxes[:,0]+2*boxes[:,4];centers=(boxes[:,:2]+boxes[:,2:4])/2
    save('crop-measurements.json',dict(baseline_padded_width_range=[int(widths.min()),int(widths.max())],baseline_center_step_max_pixels=float(np.linalg.norm(np.diff(centers,axis=0),axis=1).max()),baseline_relative_width_step_max=float(abs(np.diff(widths)/widths[:-1]).max()),fixed_width=w+2*px,fixed_height=h+2*py,fixed_center_step=0,fixed_width_step=0,full_foreground_retained=True))
    sheet=Image.new('RGB',(1600,1200),'#ecf0f5');d=ImageDraw.Draw(sheet)
    for k,i in enumerate([0,24,48,72,96,120,144,191]):
        x=(k%4)*400;y=(k//4)*600
        for q,(path,label) in enumerate([(BASE/'inputs/crops','Before'),(c,'Fixed crop')]):
            image=Image.open(path/f'{i:04d}.png');image.thumbnail((396,270));sheet.paste(image,(x+(400-image.width)//2,y+q*300+25));d.text((x+8,y+q*300+5),f'{label}: {i/24:.2f}s',fill='black')
    sheet.save(OUT/'input-sheet.jpg',quality=94)
    p=folder('baseline');shutil.copy2(BASE/'geometric/motion.npz',p/'motion.npz')
def run():
    review=json.loads((OUT/'input-review.json').read_text());assert review['proceed'];assert mocap.sha(OUT/'input-sheet.jpg')==review['sheet_hash']
    f=mocap.worker(CONFIG,'features',folder('features'),rig_input=str(BASE/'semantic-rig-input.npz'),crops=str(OUT/'crops'),reference=str(BASE/'inputs/reference_crop.png'),seed=42)
    before=np.load(BASE/'features/image_features.npz');after=np.load(f['image_features']);assert np.array_equal(before['reference'],after['reference']);assert np.array_equal(np.load(BASE/'features/joint_t5.npy'),np.load(f['joint_features']))
    p=mocap.worker(CONFIG,'predict',folder('predict'),rig_input=str(BASE/'inputs/rig_input.npz'),image_features=f['image_features'],joint_features=str(BASE/'features/joint_t5.npy'),seed=42)
    r=load_rig(RIG)
    for mode in ['geometric','learned']:
        dest=folder(mode);mocap.decode_prediction(r,BASE/'inputs/rig_input.npz',p['raw_prediction'],dest,mode)
    skeleton_preview(SimpleNamespace(ffmpeg_bin='ffmpeg'),r,OUT/'geometric/motion.npz',BASE/'inputs/rig_input.npz',OUT/'crops',OUT/'geometric')
    m0=np.load(BASE/'geometric/motion.npz');m1=np.load(OUT/'geometric/motion.npz');V0=skin(r,m0['R'],m0['position']);V1=skin(r,m1['R'],m1['position']);H=float(np.ptp(r.verts_arm[:,2]));oldpatches=json.loads((ROOT/'experiments/out/raccoon_mocap_feet_bounded/metrics.json').read_text())['regions'];report={}
    for name,region in oldpatches.items():
        ids=region['indices'];jerk=lambda v:float(np.percentile(np.linalg.norm(np.diff(v[:,ids],n=3,axis=0)*24**3,axis=-1)/H,95));extent=lambda v:float(np.linalg.norm(np.ptp(v[:120,ids].mean(1),axis=0)))
        report[name]=dict(jerk_baseline=jerk(V0),jerk_fixed_crop=jerk(V1),jerk_ratio=jerk(V1)/jerk(V0),walk_range_ratio=extent(V1)/extent(V0),native_surface_change_p95_over_height=float(np.percentile(np.linalg.norm(V1[:,ids]-V0[:,ids],axis=-1)/H,95)))
    ratios=[v['jerk_ratio'] for v in report.values()];gate=bool(np.mean(ratios)<=.9 and max(ratios)<=1.05 and all(.9<=v['walk_range_ratio']<=1.1 for v in report.values()))
    batch0=np.load(BASE/'predict/batch.npz');batch1=np.load(OUT/'predict/batch.npz');changed=[k for k in batch0.files if not np.array_equal(batch0[k],batch1[k])];assert changed==['image_embed'],changed
    save('metrics.json',dict(technical_status='passed',numeric_crop_gate='passed' if gate else 'failed',mean_paw_jerk_ratio=float(np.mean(ratios)),regions=report,changed_model_batch_fields=changed,reference_features_identical=True,joint_features_identical=True,limits='Motion-range and temporal proxies do not establish 3D accuracy. Compare unfiltered geometric outputs at native 24fps; earlier smoothing is not applied.'))
    print(json.dumps(json.loads((OUT/'metrics.json').read_text()),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);globals()[parser.parse_args().stage]()
