"""Package and audit the single landmark fall trial without refitting."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from animagic import bvh,vcache
from animagic.stages.motion_quality import roundtrip_errors
from experiments.salvage_landmark_fall import OUT,SOURCE,RIG,GLB,BASE,digest,save,read_inputs


def frames():
    OUT.mkdir(parents=True,exist_ok=True);folder=OUT/'source_frames';folder.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(SOURCE))
    for f in [0,15,30,45,53,68,90,118,8,38,60,105]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,a=cap.read();assert ok
        im=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB));im.save(folder/f'{f:04d}.png')
        small=im.resize((640,360));d=ImageDraw.Draw(small)
        for x in range(0,640,40):d.line((x,0,x,360),fill='gray');d.text((x+2,2),str(x),fill='black')
        for y in range(40,360,40):d.line((0,y,640,y),fill='gray');d.text((2,y+2),str(y),fill='black')
        small.save(folder/f'{f:04d}_grid.png')


def video(folder,out,fps):
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate',str(fps),'-i',str(folder/'%04d.jpg'),
                    '-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)


def package():
    cap=cv2.VideoCapture(str(SOURCE))
    side=OUT/'comparison_frames';other=OUT/'comparison_other_frames'
    side.mkdir(exist_ok=True);other.mkdir(exist_ok=True)
    for f in range(120):
        ok,a=cap.read();assert ok
        source=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)).resize((640,360))
        im=Image.new('RGB',(1920,390),'white');d=ImageDraw.Draw(im)
        for i,(label,frame) in enumerate([
            ('AI source',source),
            ('Saved GPU motion / same SkinTokens rig',Image.open(OUT/f'mesh_frames/baseline_side/{f:04d}.png')),
            ('Landmark + contact fit / rejected diagnostic',Image.open(OUT/f'mesh_frames/candidate_side/{f:04d}.png'))]):
            im.paste(frame,(i*640,30));d.text((i*640+8,8),f'{label} | {f/24:.2f}s',fill='black')
        im.save(side/f'{f:04d}.jpg',quality=92)
        im=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(im)
        for i,name in enumerate(['baseline_side','candidate_side','baseline_orthogonal','candidate_orthogonal']):
            x=(i%2)*640;y=(i//2)*390
            im.paste(Image.open(OUT/f'mesh_frames/{name}/{f:04d}.png'),(x,y+30))
            d.text((x+8,y+8),f'{name} | {f/24:.2f}s | alternate view is a reconstruction, not evidence',fill='black')
        im.save(other/f'{f:04d}.jpg',quality=92)
    for folder,name in [(side,'comparison'),(other,'comparison_other_views')]:
        video(folder,OUT/(name+'.mp4'),24);video(folder,OUT/(name+'_slow.mp4'),8)
    sheet=Image.new('RGB',(1280,780*3),'white')
    for i,f in enumerate([45,90,105]):sheet.paste(Image.open(other/f'{f:04d}.jpg'),(0,i*780))
    sheet.save(OUT/'mesh_review_phases.jpg')
    # A dense ending strip exposes the excursion between equal annotated poses.
    sheet=Image.new('RGB',(1280,195*6),'white')
    for i,f in enumerate(range(90,120,5)):
        im=Image.open(other/f'{f:04d}.jpg').crop((0,0,1280,390)).resize((1280,390))
        im=im.resize((640,195))
        sheet.paste(im,(0,i*195))
        src=Image.open(side/f'{f:04d}.jpg').crop((0,30,640,390)).resize((320,180))
        sheet.paste(src,(640,i*195+15))
        d=ImageDraw.Draw(sheet);d.text((968,i*195+20),f'frame {f} / {f/24:.2f}s',fill='black')
    sheet.save(OUT/'ending_review.jpg')


def audit():
    rig,cam,_,_=read_inputs();protocol=json.loads((OUT/'protocol.json').read_text())
    for path,h in protocol['inputs'].items():assert digest(ROOT/path)==h,path
    for file,key in [('annotations','annotations'),('contacts','contacts'),('surface_regions','regions')]:
        assert digest(OUT/(file+'.json'))==protocol[key+'_sha256']
    assert digest(ROOT/'experiments/salvage_landmark_fall.py')==protocol['solver_sha256']
    z=np.load(OUT/'candidate.npz');motion=bvh.load(OUT/'candidate.bvh');P,R=bvh.forward_kinematics(motion)
    idx=[motion.index(n)for n in rig.bone_names]
    ep=float(abs(P[:,idx]-z['position']).max());er=float(abs(R[:,idx]-z['R']).max())
    assert ep<1e-5 and er<1e-6
    bake=vcache.load(OUT/'export/bake.npz');reimport=vcache.load(OUT/'export/quality/glb_reimport.npz')
    model=np.load(OUT/'candidate_mesh.npz');cache=dict(verts=model['verts'],faces=model['faces'],fps=24,up='z')
    e,kind=roundtrip_errors(bake,cache);rt,rt_kind=roundtrip_errors(reimport,bake)
    assert e is not None and e.max()<1e-5 and rt is not None and rt.max()<1e-5
    timings={}
    for name in ['comparison','comparison_slow','comparison_other_views','comparison_other_views_slow','skeleton','skeleton_slow']:
        cap=cv2.VideoCapture(str(OUT/(name+'.mp4')))
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        decoded=0
        while cap.read()[0]:decoded+=1
        assert frames==decoded==120
        assert abs(fps-(8 if 'slow' in name else 24))<1e-6
        timings[name]=dict(frames=frames,fps=fps,seconds=frames/fps)
    render=json.loads((OUT/'blender_render_audit.json').read_text());other=dict(render['source_camera'])
    other['matrix_world']=render['orthogonal_matrix'];other['lens_mm']=render['orthogonal_lens_mm']
    from animagic.camera import PinholeCamera
    review_camera=PinholeCamera.from_blender(other)
    bounds=[]
    for variant in ['baseline','candidate']:
        points=np.load(OUT/(variant+'_mesh.npz'))['verts'].reshape(-1,3);uv=review_camera.project(points)
        bounds.append(dict(variant=variant,min_px=uv.min(0).tolist(),max_px=uv.max(0).tolist()))
        assert (uv.min(0)>0).all() and (uv.max(0)<[1280,720]).all()
    report=dict(immutable_inputs_verified=True,bvh_joint_max_error=ep,bvh_rotation_max_error=er,
                model_vs_blender_max=float(e.max()),model_vs_blender_comparison=kind,
                glb_roundtrip_max=float(rt.max()),glb_comparison=rt_kind,video_timings=timings,
                orthogonal_bounds=bounds,scope='File decoding/timing and exact geometry checks; no continuous playback or target-engine approval.')
    save(OUT/'validation.json',report)
    metrics=json.loads((OUT/'metrics.json').read_text())
    artifacts=['candidate.npz','candidate.bvh','baseline.npz','annotations.json','contacts.json','protocol.json',
               'metrics.json','controls.json','validation.json','comparison.mp4','comparison_slow.mp4',
               'comparison_other_views.mp4','comparison_other_views_slow.mp4','skeleton_phases.jpg',
               'mesh_review_phases.jpg','ending_review.jpg','export/animated.glb','export/quality/report.json']
    hashes={name:digest(OUT/name) for name in artifacts}
    save(OUT/'review.json',dict(reviewer='Codex agent',date='2026-09-12',artifact_hashes=hashes,
         input_hashes=protocol['inputs'],status='rejected',
         reason='Contact height improves but between-keyframe body/head excursions, hidden-limb ambiguity and ending motion remain unacceptable. Median held-out improvement hides impact/region regressions.',
         stages=dict(source='accepted for this diagnostic, calibration/hidden depth unknown',skeleton='rejected',
                     contacts='needs_review; lower height residual but material slip remains',
                     deformation='rejected for delivery; unchanged unqualified binding, regional strain regressions',
                     ending='rejected',surface_export_roundtrip='accepted technically',target_engine='not_checked',generalization='not_checked'),
         visual_scope='Agent inspected original source grids, annotated impact, skeleton phase comparisons, original-material mesh phases from side and orthogonal cameras, and dense ending strip. Normal/slow files were generated and decoded; continuous playback was not observed.',
         prior_decision='Previous integrated fall remains rejected; this trial does not overwrite it.',user_acceptance=None,
         next_hypothesis='Temporally shared pose/root curves and explicit torso support/orientation evidence, tested first on known motion with the same sparse visibility mask. Keep contacts on material surfaces and report held-out worst-frame errors.'))
    save(OUT/'summary.json',dict(status='rejected',technical_status='needs_review',export={},
         candidate_export={'glb':str(OUT/'export/animated.glb')},
         comparison=str(OUT/'comparison.mp4'),review=str(OUT/'review.json'),
         heldout_median_improvement_fraction=metrics['heldout_median_improvement_fraction'],
         rigging_reran=False,gpu_inference_reran=False,automatic_landmark_detector=False))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ['frames','package','audit']
    globals()[sys.argv[1]]()
