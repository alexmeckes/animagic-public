"""Review the actual fixed-motion binding export and preserve regional regressions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animagic import vcache
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.motion_quality import evaluate_mesh, sha256
from experiments.repair_salvage_bindings import OUT, SOURCE
from experiments.render_salvage_authored import render
from experiments.render_salvage_stride import main as render_stride


def boot_strain(rig, vertices):
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    length=np.linalg.norm(rig.verts_world[edges[:,0]]-rig.verts_world[edges[:,1]],axis=1)
    result={}
    for side,mask in [('L',rig.verts_world[:,0]>=0),('R',rig.verts_world[:,0]<0)]:
        mask=mask & (rig.verts_world[:,2]<=.11)
        selected=mask[edges].all(1)&(length>rig.diag*1e-6)
        e=edges[selected]
        strain=np.abs(np.linalg.norm(vertices[:,e[:,0]]-vertices[:,e[:,1]],axis=-1)/length[selected]-1)*100
        result[side]={'peak_pct':float(strain.max()),'edges':len(e)}
    return result


def main(out, previous=Path('experiments/out/salvage_run_pilot/whole_stride/grounded'), source=SOURCE):
    render_stride(out, previous/'review/front.mp4', 'Same run / previous bindings',
                  'Same run / repaired bindings', 'Repaired bindings')
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    sheet=Image.new('RGB',(2560,1296),'#19202a');draw=ImageDraw.Draw(sheet)
    names=['Neutral','Left 45 deg','Right 45 deg','Left 65 deg','Right 65 deg']
    for j,view in enumerate(['front','side_high']):
        for k,label in enumerate(['before','after']):
            p=out/'poses'/label
            render(p/'animated.glb',p/'bake.npz',view,p/f'{view}.mp4',['--sample-frames','1','2','3','4','5'])
            for i,name in enumerate(names):
                x,y=i*512,(j*2+k)*324
                sheet.paste(Image.open(p/f'{view}_{i+1:03}.png'),(x,y+36))
                draw.text((x+10,y+8),f'{label} / {view} / {name}',font=font,fill='white')
    sheet.save(out/'review/heldout_poses.png')
    if (out/'challenge').exists():
        names=['Neutral','Deep crouch','Left stride + spread','Right stride + spread','Both knees bent']
        for j,view in enumerate(['front','side_high']):
            for k,label in enumerate(['before','after']):
                p=out/'challenge'/label
                render(p/'animated.glb',p/'bake.npz',view,p/f'{view}.mp4',['--sample-frames','1','2','3','4','5'])
                for i,name in enumerate(names):
                    x,y=i*512,(j*2+k)*324
                    sheet.paste(Image.open(p/f'{view}_{i+1:03}.png'),(x,y+36))
                    draw.rectangle((x,y,x+511,y+35),fill='#19202a')
                    draw.text((x+10,y+8),f'{label} / {name}',font=font,fill='white')
        sheet.save(out/'review/challenge_poses.png')
    rig=load_rig(out/'rig_data.npz');before=load_rig(source/'rig_data.npz')
    run_script(Settings(),'bake_vertices',input=str(out/'animated.glb'),out=str(out/'subframes.npz'),
               start=0,end=168,fps=144,log_path=out/'subframes.log')
    sub=evaluate_mesh(rig,vcache.load(out/'subframes.npz'),playback='loop')
    (out/'subframe_quality.json').write_text(json.dumps(sub,indent=2)+'\n')
    q=json.loads((out/'quality/report.json').read_text())['artifacts']['glb']
    region=before.verts_world[:,2]<=.11
    report={
        'status':'needs_review',
        'comparison_baseline':str(previous),
        'boot_region_definition':'Rest z <= 0.11, side by x sign; geometric proxy, not a texture-certified mask.',
        'boot_region_weight_max_change':float(np.abs(rig.weights[region]-before.weights[region]).max()),
        'boot_region_actual_strain':{name:boot_strain(before,vcache.load(p/'quality/glb_reimport.npz')['verts'][:-1])
                                    for name,p in [('before',previous),('after',out)]},
        'actual_export_failed_checks':q['failed_checks'],
        'dense_144fps_failed_checks':sub['failed_checks'],
        'dense_144fps_acceleration':sub['checks']['abrupt_acceleration_pct_diag_per_second2'],
        'source_character_sha256':sha256(Path('/path/to/home/Documents/ChatGPT/salvage/assets/crew_tripo/crew_pear.glb')),
        'pose_coverage':'Neutral; independent left/right 45 and 65 degree knee bends. Discrete poses, not a timing/contact clip.',
        'limitations':['Per-region p95 strain must be read alongside peaks in the fit/refinement results.',
                       'No self-intersection, volume preservation, or general animation-suite qualification.',
                       'Held-out poses were not used in fitting, but were inspected during iteration; these are development probes, not a final untouched test set.']}
    (out/'review_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT/'boots_preserved')
    parser.add_argument('--baseline',type=Path,default=Path('experiments/out/salvage_run_pilot/whole_stride/grounded'))
    parser.add_argument('--source',type=Path,default=SOURCE)
    args=parser.parse_args();main(args.out,args.baseline,args.source)
