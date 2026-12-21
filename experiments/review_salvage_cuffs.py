"""Close cuff comparison and frozen-region evidence for the retained skin repair."""
import json
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.motion_quality import evaluate_mesh

BASE=Path('experiments/out/salvage_run_pilot/binding_repair')
BEFORE=BASE/'full_hip_multipose';OUT=BASE/'cuff_transition'


def main():
    review=OUT/'review'
    camera=json.loads(Path('experiments/out/salvage_run_pilot/review/front.camera.json').read_text())
    matrix=np.array(camera['matrix_world']);matrix[:3,3]=np.array([0.,.02,.16])+1.2*matrix[:3,2]
    camera['matrix_world']=matrix.tolist();camera['location']=matrix[:3,3].tolist()
    camera['shift_x']=camera['shift_y']=0
    camera_path=review/'cuff.camera.json';camera_path.write_text(json.dumps(camera,indent=2))
    def render(path,cache,out,extra):
        cmd=['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','--python','experiments/blender_review_export.py','--',
             '--input',str(path),'--cache',str(cache),'--cameras','experiments/out/salvage_run_pilot/review/cameras.json',
             '--view','front','--fixed-camera',str(camera_path),'--out',str(out),'--floor','0',*extra]
        with out.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    for label,p in [('before',BEFORE),('after',OUT)]:
        render(p/'animated.glb',p/'quality/glb_reimport.npz',review/f'cuff_{label}_cycle.mp4',['--first-frame','0','--drop-closure'])
        subprocess.run(['ffmpeg','-v','error','-y','-stream_loop','5','-i',str(review/f'cuff_{label}_cycle.mp4'),'-c','copy',str(review/f'cuff_{label}.mp4')],check=True)
        poses=OUT/'challenge'/label
        render(poses/'animated.glb',poses/'bake.npz',review/f'cuff_{label}_poses.mp4',['--sample-frames','1','2','3','4','5'])
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    labels=Image.new('RGBA',(1024,324),(0,0,0,0));draw=ImageDraw.Draw(labels)
    for i,label in enumerate(['Before / cuff bindings','After / cuff bindings']):
        draw.rectangle((i*512,0,i*512+511,35),fill='#19202a');draw.text((i*512+12,8),label,font=font,fill='white')
    labels.save(review/'cuff_labels.png')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'cuff_before.mp4'),'-i',str(review/'cuff_after.mp4'),'-i',str(review/'cuff_labels.png'),
        '-filter_complex','[0:v]pad=512:324:0:36[a];[1:v]pad=512:324:0:36[b];[a][b]hstack[ab];[ab][2:v]overlay[out]',
        '-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'cuff_comparison.mp4')],check=True)
    sheet=Image.new('RGB',(2560,648),'#19202a');draw=ImageDraw.Draw(sheet)
    for row,label in enumerate(['before','after']):
        for col,name in enumerate(['Neutral','Deep flexion','Left + spread','Right + spread','Both knees bent']):
            sheet.paste(Image.open(review/f'cuff_{label}_poses_{col+1:03}.png'),(col*512,row*324+36))
            draw.text((col*512+10,row*324+8),label+' / '+name,font=font,fill='white')
    sheet.save(review/'cuff_pose_comparison.png')
    rig=load_rig(BEFORE/'rig_data.npz');new=load_rig(OUT/'rig_data.npz')
    before=vcache.load(BEFORE/'quality/glb_reimport.npz');after=vcache.load(OUT/'quality/glb_reimport.npz')
    new_weights=new.weights
    if (OUT/'source_vertex_mapping.npy').exists():
        mapping=np.load(OUT/'source_vertex_mapping.npy')
        after=dict(after,verts=after['verts'][:,mapping],faces=rig.faces)
        new_weights=new.weights[mapping]
    q=evaluate_mesh(rig,after,playback='loop')
    (OUT/'frozen_region_quality.json').write_text(json.dumps(q,indent=2)+'\n')
    fixed=rig.verts_world[:,2]<=.075
    metadata=json.loads(Path('experiments/out/salvage_run_pilot/whole_stride/result.json').read_text())
    contact={};v=after['verts'][:-1];floor=rig.verts_world[:,2].min()
    for j,side in enumerate('LR'):
        ids=np.flatnonzero((rig.weights[:,rig.bone_names.index(side+'_Foot')]>.7)&(rig.verts_world[:,2]<floor+.008*rig.diag))
        center=v[:,ids].mean(1);velocity=(np.roll(center,-1,axis=0)-center)*72
        distance=(np.arange(84)/3-metadata['stance_centers_source_phase'][j]+14)%28-14
        core=(abs(distance)<=3)&(abs(np.roll(distance,-1))<=3)
        contact[side]={'belt_compensated_slip_pct_diag_s':float(np.linalg.norm(velocity[core,:2]-[0,metadata['belt_speed']],axis=1).max()/rig.diag*100),
                       'sole_height_spread_pct_diag':float(np.ptp(v[:,ids,2],axis=1)[core].max()/rig.diag*100)}
    report={'status':'needs_review','protected_height':.075,
            'protected_weight_max_change':float(np.abs(new_weights[fixed]-rig.weights[fixed]).max()),
            'protected_actual_motion_max_change':float(np.abs(after['verts'][:,fixed]-before['verts'][:,fixed]).max()),
            'frozen_region_failures':q['failed_checks'],
            'frozen_foot_strain':{p['bone']:p['checks']['edge_strain_pct']['peak'] for p in q['paws']},
            'in_place_contact_diagnostic':contact,'inferred_belt_speed':metadata['belt_speed'],
            'contact_assumptions':'Saved stance centers and belt speed are inferred, not ground truth; stationary-ground failures remain reported.',
            'interpolation_trial':'smooth_playback is rejected for delivery: Blender ignores supplied cubic tangents; Godot acceleration still fails at dense sampling.',
            'scope':'Original run key poses and interpolation retained. See export_result.json for surface changes. No universal defaults or source-asset replacement.'}
    (OUT/'cuff_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--before',type=Path,default=BEFORE)
    args=parser.parse_args();OUT=args.out;BEFORE=args.before
    (OUT/'review').mkdir(exist_ok=True)
    main()
