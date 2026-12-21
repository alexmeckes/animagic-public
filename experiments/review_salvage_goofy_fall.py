"""Inspect the natural/goofy fall candidate without changing its motion."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from animagic import vcache
from animagic.blender_runner import run_script
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.motion_quality import check_export
from animagic.stages.playback import settled_end
from animagic.stages.rig_quality import pose_sheet
from experiments.conditioned_binding_audit import corner_rows
from experiments.evaluate_salvage_skintokens import strain_metrics
from experiments.exp_sv4d_fox import blender_camera
from experiments.preserve_salvage_mesh import preserve,read
from experiments.salvage_goofy_fall import OUT,CHAR,CACHED,CONCEPT,sha,dump
from animagic.workspace import slugify


def main():
    manifests = list((CHAR/'concepts').glob(slugify(CONCEPT)+'--side_high--tex--one-shot/manifest.json'))
    assert len(manifests)==1, manifests
    manifest = json.loads(manifests[0].read_text());cdir=manifests[0].parent
    skel = manifest['stages']['skeletal']['outputs']
    review=OUT/'review';review.mkdir(parents=True,exist_ok=True)
    neutral=CHAR/'rig/rigged.glb';candidate=review/'animated.glb'
    if not candidate.exists():
        shutil.copyfile(skel['out'],candidate)
        preserve(neutral,candidate)
    rig=load_rig(CHAR/'rig/rig_data.npz');m=np.load(cdir/'ik/motion.npz')
    assert m['bone_names'].tolist()==rig.bone_names
    R,t=m['R'],m['t'];fps=float(m['fps']);v=motion_vertices(rig,R,t)
    vcache.save(review/'expected.npz',v,rig.faces,fps=fps,up='z',objects=rig.objects)
    # Same exact motion/rest skeleton, only dense versus frozen export weights.
    dense=load_rig(CACHED/'evaluation_reference.npz')
    rows,coverage=corner_rows(dense.verts_world,dense.faces,rig.verts_world,rig.faces,rig.diag*1e-5)
    names=json.loads((CACHED/'semantic_map.json').read_text())
    semantic=[names[n] for n in dense.bone_names]
    columns=np.array([semantic.index(n) for n in rig.bone_names])
    assert np.max(abs(dense.heads[columns]-rig.heads))<rig.diag*1e-5
    dense_rig=replace(rig,weights=dense.weights[rows][:,columns])
    vd=motion_vertices(dense_rig,R,t)
    regions={k:a[rows] for k,a in np.load(CACHED/'regions.npz').items()}
    report={'motion_sha256':sha(cdir/'ik/motion.npz'),'export_sha256':sha(candidate),
        'frame_count':len(R),'fps':fps,'correspondence':coverage,
        'scope':'Frozen recovered motion on identical prepared skeleton; dense/compressed comparison cannot validate that motion.',
        'dense':strain_metrics(rig,vd,regions),'fit4':strain_metrics(rig,v,regions),
        'settled_end':settled_end(v,fps,rig.diag),
        'compression_peak_displacement_pct_diag':float(np.linalg.norm(v-vd,axis=-1).max()/rig.diag*100)}
    root=int(np.flatnonzero(rig.parents<0)[0]);head=rig.bone_names.index('Head');hip=rig.bone_names.index('Hip')
    p=rig.arm_to_world(rig.heads[None]+t)
    # Inventory torso/root motion; inversion is neither required nor rewarded for this fall.
    inverted=np.flatnonzero(p[:,head,2]<p[:,hip,2])
    report['skeleton']={'head_below_hip_frames':inverted.tolist(),
        'head_below_hip_seconds':len(inverted)/fps,
        'root_up_min':float(R[:,root,2,2].min()),
        'root_translation_range':np.ptp(t[:,root],axis=0).tolist(),
        'note':'Pose inventory only; this natural fall does not require a full rotation or inversion.'}
    dump(review/'motion_checks.json',report)
    sample=np.linspace(0,len(R)-1,12).astype(int)
    for name,vertices in [('fit4',v),('dense',vd)]:
        pose_sheet(rig,{'verts':vertices[sample],'names':[f'{i/fps:.2f}s' for i in sample],
            'front':np.array([0.,-1.,0.])},review/f'{name}_sheet.png')
    check_export(Settings(),CHAR/'rig/rig_data.npz',{'glb':str(candidate)},review/'quality',
        frames=len(R),fps=fps,playback='one-shot',expected=review/'expected.npz',first_frame=1)
    cameras=json.loads((CHAR/'rig/turnaround/cameras.json').read_text())
    params=cameras['cameras']['side_high'];cam=PinholeCamera.from_blender(params)
    # Project the recovered skeleton over the unchanged source camera/video.
    pixels=cam.project(p.reshape(-1,3)).reshape(len(R),rig.n_bones,2)
    cap=cv2.VideoCapture(str(OUT/'reference.mp4'))
    encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','640x360','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18',
        '-pix_fmt','yuv420p',str(review/'skeleton_overlay.mp4')],stdin=subprocess.PIPE)
    try:
        for frame in range(len(R)):
            ok,raw=cap.read();assert ok
            im=Image.fromarray(cv2.cvtColor(cv2.resize(raw,(640,360)),cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im)
            xy=pixels[frame]*np.array([640/cam.width,360/cam.height])
            for b,parent in enumerate(rig.parents):
                if parent>=0:
                    color='#ff4560' if rig.bone_names[b].startswith('L_') else '#23ff89' if rig.bone_names[b].startswith('R_') else '#ffffff'
                    d.line([tuple(xy[b]),tuple(xy[parent])],fill=color,width=3)
            d.text((8,8),f'Recovered skeleton / {frame/fps:.2f}s',fill='black')
            encoder.stdin.write(im.tobytes())
    finally:
        cap.release();encoder.stdin.close()
    assert encoder.wait()==0
    center=(rig.verts_world.min(0)+rig.verts_world.max(0))/2
    cameras['cameras']['opposite']=blender_camera(cam.orbited(center,[0,0,1],np.pi),params)
    dump(review/'cameras.json',cameras)
    for view in ['side_high','opposite']:
        out=review/(view+'.mp4')
        if not out.exists():
            run_script(Settings(),'review_animation',input=str(candidate),cache=str(review/'expected.npz'),
                cameras=str(review/'cameras.json'),view=view,out=str(out),floor=float(rig.verts_world[:,2].min()),
                first_frame=1,log_path=review/(view+'.log'))
        print('Rendered',view,flush=True)
    # Three synchronized 8-second views, not a looping run comparison helper.
    videos=[OUT/'reference.mp4',review/'side_high.mp4',review/'opposite.mp4']
    labels=Image.new('RGBA',(1536,324),(0,0,0,0));draw=ImageDraw.Draw(labels)
    for i,title in enumerate(['Generated reference (tracking colors)','Recovered character: source side','Recovered character: opposite side']):
        draw.rectangle((i*512,0,(i+1)*512,35),fill='#19202a');draw.text((i*512+10,10),title,fill='white')
    labels.save(review/'labels.png')
    args=['ffmpeg','-v','error','-y']
    for video in videos:args+=['-i',str(video)]
    args+=['-i',str(review/'labels.png')]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(3))
    filters+=';[v0][v1][v2]hstack=inputs=3:shortest=1[grid];[grid][3:v]overlay=0:0[out]'
    args+=['-filter_complex',filters,'-map','[out]','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(review/'comparison.mp4')]
    subprocess.run(args,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison.mp4'),'-vf','setpts=2*PTS',
        '-an','-c:v','libx264','-crf','18',str(review/'comparison_slow.mp4')],check=True)
    dump(review/'artifacts.json',{'hashes':{str(p):sha(p) for p in [candidate,review/'comparison.mp4',
        review/'comparison_slow.mp4',review/'motion_checks.json',review/'quality/report.json']},
        'source_manifest':str(manifests[0]),'new_gpu_calls':False,'status':'needs_review'})

if __name__=='__main__':main()
