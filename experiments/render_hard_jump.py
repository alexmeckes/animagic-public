"""Review the frozen hard-motion run without changing its animation."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

sys.path.insert(0,str(Path.cwd()))
from animagic import vcache
from animagic.blender_runner import run_script
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.pipeline import character_assets
from animagic.rig import load_rig
from animagic.stages.export import export_skeletal
from animagic.stages.playback import settled_end
from experiments.exp_sv4d_fox import blender_camera

OUT=Path('experiments/out/hard_jump')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n')


def main():
    summary=json.loads((OUT/'concept.json').read_text())
    cdir=Path(summary['dir']);m=json.loads((cdir/'manifest.json').read_text())
    assets=character_assets(Settings(),'raccoon_fresh');rig=load_rig(assets['rig_data'])
    review=OUT/'review';review.mkdir(exist_ok=True)
    cameras=json.loads(Path(assets['cameras_json']).read_text())
    source=cameras['cameras']['side_high']
    cam=PinholeCamera.from_blender(source)
    center=(rig.verts_world.min(0)+rig.verts_world.max(0))/2
    cameras['cameras']['opposite']=blender_camera(cam.orbited(center,[0,0,1],np.pi),source)
    # Widen review cameras consistently before seeing the result, for jump/body motion.
    for name in ['front','opposite']:
        for prop in ['lens_mm','shift_x','shift_y']:
            cameras['cameras'][name][prop]*=.8
    dump(review/'cameras.json',cameras)
    ik=m['stages']['ik']['outputs'];skel=m['stages']['skeletal']['outputs']
    for view in ['front','opposite']:
        folder=review/view
        if not (folder/'manifest.json').exists():
            res=export_skeletal(Settings(preview_size=512),assets['rigged'],Path(ik['bvh']),folder,
                camera_json=review/'cameras.json',camera_view=view,follow_root=True,
                bake_npz=folder/'bake.npz',log_dir=folder/'logs')
            dump(folder/'manifest.json',res)
        print('Reviewed camera',view,flush=True)
    before=vcache.load(Path(skel['bake_npz']))
    fps=float(before['fps']);T=len(before['verts'])
    assert abs(fps-24)<1e-5,'Adjust verification to actual key times before comparing'
    run_script(Settings(),'bake_vertices',input=skel['out'],out=str(review/'reimport.npz'),
        start=1,end=T,log_path=review/'reimport.log')
    after=vcache.load(review/'reimport.npz')['verts']
    error=np.linalg.norm(after-before['verts'],axis=-1)
    assert np.isfinite(after).all() and error.max()/rig.diag<1e-4
    raw=Path(skel['out']).read_bytes();length=struct.unpack_from('<I',raw,12)[0];gltf=json.loads(raw[20:20+length])
    sampler_times=[gltf['accessors'][s['input']] for a in gltf.get('animations',[]) for s in a['samplers']]
    check={'frames':T,'fps':fps,'vertices':after.shape[1],'triangles':len(before['faces']),
        'bones':len(gltf['skins'][0]['joints']),'materials':len(gltf.get('materials',[])),
        'animations':len(gltf.get('animations',[])),'max_position_difference':float(error.max()),
        'max_position_difference_pct_diag':float(error.max()/rig.diag*100),
        'first_key_seconds':min(a['min'][0] for a in sampler_times),
        'last_key_seconds':max(a['max'][0] for a in sampler_times),
        'settled_end':settled_end(after,fps,rig.diag),
        'stages':{k:{'seconds':v.get('outputs',{}).get('seconds'),'status':v['status']} for k,v in m['stages'].items()},
        'routing':summary['route'],'cleanup':ik.get('cleanup'),
        'ground_truth':False}
    dump(review/'checks.json',check)
    videos=[summary['export']['source_video'],skel['preview'],str(review/'opposite/preview.mp4'),str(review/'front/preview.mp4')]
    labels=Image.new('RGBA',(1024,648),(0,0,0,0));d=ImageDraw.Draw(labels)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
    for i,title in enumerate(['Generated action video','Recovered mesh: source camera','Recovered mesh: opposite camera','Recovered mesh: front camera']):
        x,y=(i%2)*512,(i//2)*324
        d.rectangle((x,y,x+511,y+35),fill='#19202a');d.text((x+12,y+7),title,fill='white',font=font)
    labels.save(review/'labels.png')
    cmd=['ffmpeg','-v','error','-y']
    for p in videos:cmd+=['-i',p]
    filters=';'.join(f'[{i}:v]scale=512:288,fps=24,setsar=1,pad=512:324:0:36[v{i}]' for i in range(4))
    filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|512_0|0_324|512_324:shortest=1[grid];[grid][4:v]overlay=0:0[out]'
    cmd+=['-i',str(review/'labels.png'),'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-crf','18',str(review/'comparison.mp4')]
    subprocess.run(cmd,check=True)
    print(review/'comparison.mp4',flush=True)

if __name__=='__main__':main()
