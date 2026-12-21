"""Review raw/anchored GPU surface and rig fit, with a shared comparison camera."""
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from animagic import vcache
from animagic.blender_runner import run_script
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.export import export_vertex_cache
from animagic.stages.motion_quality import check_export
from animagic.stages.playback import settled_end
from animagic.workspace import slugify
from experiments.exp_sv4d_fox import blender_camera
from experiments.preserve_salvage_mesh import preserve
from experiments.salvage_goofy_fall_rdmesh import OUT,BASELINE,CHAR,NAME,CONCEPT,NEUTRAL,VIDEO,settings,sha,dump


def main():
    s=settings();cdir=OUT/'runs'/NAME/'concepts'/(slugify(CONCEPT)+'--side_high--tex--one-shot')
    m=json.loads((cdir/'manifest.json').read_text());rig=load_rig(CHAR/'rig/rig_data.npz')
    review=OUT/'review';review.mkdir(exist_ok=True)
    raw=cdir/'recon/cache.npz';anchored=cdir/'fit/target.npz';fitted=cdir/'fit/fitted.npz'
    skel=m['stages']['skeletal']['outputs'];retained=review/'skeletal/animated.glb';retained.parent.mkdir(exist_ok=True)
    if not retained.exists():
        shutil.copyfile(skel['out'],retained);preserve(NEUTRAL,retained)
    surfaces={}
    for label,path in [('raw',raw),('anchored',anchored)]:
        folder=review/label;folder.mkdir(exist_ok=True)
        if not (folder/'export.json').exists():
            result=export_vertex_cache(s,NEUTRAL,path,folder,preview=False,log_dir=folder/'logs');dump(folder/'export.json',result)
        surfaces[label]=folder/'animated.glb'
    caches={label:vcache.load(p) for label,p in [('raw',raw),('anchored',anchored),('skeletal',fitted)]}
    T=len(caches['raw']['verts']);fps=caches['raw']['fps']
    old=vcache.load(BASELINE/'review/expected.npz')['verts']
    x=np.linspace(0,len(old)-1,T);i=np.floor(x).astype(int);a=(x-i)[:,None,None]
    old_resampled=old[i]*(1-a)+old[np.minimum(i+1,len(old)-1)]*a
    extent=np.concatenate([x['verts'] for x in caches.values()]+[old_resampled],axis=1)
    vcache.save(review/'camera_extent.npz',extent,rig.faces,fps,'z',extra={'purpose':np.str_('Comparison framing only; concatenated point clouds, not an exported mesh')})
    cameras=json.loads((CHAR/'rig/turnaround/cameras.json').read_text());params=cameras['cameras']['side_high'];cam=PinholeCamera.from_blender(params)
    center=(extent.min((0,1))+extent.max((0,1)))/2
    cameras['cameras']['opposite']=blender_camera(cam.orbited(center,[0,0,1],np.pi),params);dump(review/'cameras.json',cameras)
    assets={**surfaces,'skeletal':retained,'baseline':BASELINE/'review/animated.glb'}
    for view in ['side_high','opposite']:
        fixed=None
        for label,asset in assets.items():
            folder=review/label;folder.mkdir(exist_ok=True);out=folder/(view+'.mp4')
            if not out.exists():
                run_script(s,'review_animation',input=str(asset),cache=str(review/'camera_extent.npz'),
                    cameras=str(review/'cameras.json'),view=view,out=str(out),floor=float(rig.verts_world[:,2].min()),
                    fixed_camera=str(fixed) if fixed else None,first_frame=1,log_path=folder/(view+'.log'))
            if fixed is None:fixed=folder/(view+'.camera.json')
            print('Rendered',label,view,flush=True)
    checks={}
    for label,asset in [('raw',surfaces['raw']),('anchored',surfaces['anchored']),('skeletal',retained)]:
        cache={'raw':raw,'anchored':anchored,'skeletal':fitted}[label]
        checks[label]=check_export(s,CHAR/'rig/rig_data.npz',{'glb':str(asset)},review/label/'quality',
            frames=T,fps=fps,playback='one-shot',expected=cache,first_frame=1)
    dump(review/'checks.json',{'frames':T,'fps':fps,'source_frames':120,
        'time_note':'Shared pipeline maps the 5-second source interval to 121 samples; the final baseline sample is held for the last comparison frame.',
        'source_sha256':sha(VIDEO),'neutral_sha256':sha(NEUTRAL),'raw_native_sha256':sha(OUT/'recon/rdmesh.glb'),
        'fit':m['stages']['fit']['outputs'],'route':m['stages']['route']['outputs'],
        'settle':{k:settled_end(v['verts'],fps,rig.diag) for k,v in caches.items()},
        'quality':{k:{'status':v['status'],'report':v['report']} for k,v in checks.items()},
        'scope':'Raw neural surface, first-frame anchoring and rig-fit effects kept separate; shared fixed cameras fit all variants. No source or 3D ground-truth acceptance inferred.'})
    for view in ['side_high','opposite']:
        files=[VIDEO,review/'baseline'/f'{view}.mp4',review/'raw'/f'{view}.mp4',review/'skeletal'/f'{view}.mp4']
        labels=Image.new('RGBA',(1024,648),(0,0,0,0));draw=ImageDraw.Draw(labels);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
        for n,title in enumerate(['Source reference','Previous tracking / IK','R-DMesh raw surface','R-DMesh fitted to SkinTokens rig']):
            x,y=n%2*512,n//2*324;draw.rectangle((x,y,x+511,y+35),fill='#19202a');draw.text((x+10,y+9),title,fill='white',font=font)
        labels.save(review/'labels.png');cmd=['ffmpeg','-v','error','-y']
        for f in files:cmd+=['-i',str(f)]
        cmd+=['-i',str(review/'labels.png')]
        filters=';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
        filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[g];[g][4:v]overlay=0:0[o]'
        cmd+=['-filter_complex',filters,'-map','[o]','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(review/f'comparison_{view}.mp4')]
        subprocess.run(cmd,check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(review/'comparison_side_high.mp4'),'-vf','setpts=2*PTS','-an','-c:v','libx264','-crf','18',str(review/'comparison_slow.mp4')],check=True)
    paths=[*assets.values(),review/'comparison_side_high.mp4',review/'comparison_opposite.mp4',review/'comparison_slow.mp4',review/'checks.json']
    dump(review/'artifacts.json',{'hashes':{str(p):sha(p) for p in paths},'status':'needs_review'})

if __name__=='__main__':main()
