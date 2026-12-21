"""Package, export and validate the continuous-curve trial without refitting."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic import bvh,vcache
from animagic.camera import PinholeCamera
from animagic.stages.motion_quality import roundtrip_errors
from experiments.salvage_curve_fall import OUT,PREVIOUS,Model,verify
from experiments.salvage_landmark_fall import read_inputs,digest,save,SOURCE,RIG,GLB
from experiments.review_salvage_landmark_fall import video


def package():
    cap=cv2.VideoCapture(str(SOURCE));side=OUT/'comparison_frames';other=OUT/'comparison_other_frames'
    side.mkdir(exist_ok=True);other.mkdir(exist_ok=True)
    for f in range(120):
        ok,a=cap.read();assert ok
        source=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)).resize((640,360))
        im=Image.new('RGB',(1920,390),'white');d=ImageDraw.Draw(im)
        for i,(label,frame)in enumerate([
            ('AI source',source),
            ('Previous landmark fit',Image.open(OUT/f'mesh_frames/baseline_side/{f:04d}.png')),
            ('Continuous curves + body support | diagnostic',Image.open(OUT/f'mesh_frames/candidate_side/{f:04d}.png'))]):
            im.paste(frame,(i*640,30));d.text((i*640+8,8),f'{label} | {f/24:.2f}s',fill='black')
        im.save(side/f'{f:04d}.jpg',quality=92)
        im=Image.new('RGB',(1280,780),'white');d=ImageDraw.Draw(im)
        for i,name in enumerate(['baseline_side','candidate_side','baseline_orthogonal','candidate_orthogonal']):
            x=(i%2)*640;y=(i//2)*390;im.paste(Image.open(OUT/f'mesh_frames/{name}/{f:04d}.png'),(x,y+30))
            d.text((x+8,y+8),f'{name} | {f/24:.2f}s | alternate view is inferred',fill='black')
        im.save(other/f'{f:04d}.jpg',quality=92)
    for folder,name in [(side,'comparison'),(other,'comparison_other_views')]:
        video(folder,OUT/(name+'.mp4'),24);video(folder,OUT/(name+'_slow.mp4'),8)
    sheet=Image.new('RGB',(1280,780*4),'white')
    for i,f in enumerate([38,53,68,105]):sheet.paste(Image.open(other/f'{f:04d}.jpg'),(0,i*780))
    sheet.save(OUT/'mesh_review_phases.jpg')
    sheet=Image.new('RGB',(1440,293*6),'white')
    for i,f in enumerate([0,30,38,53,90,105]):
        sheet.paste(Image.open(side/f'{f:04d}.jpg').resize((1440,293)),(0,293*i))
    sheet.save(OUT/'source_mesh_phases.jpg')


def export():
    from animagic.config import Settings
    from animagic.stages.export import export_skeletal
    from animagic.stages.motion_quality import check_export
    from animagic.blender_runner import run_script
    s=Settings(_env_file=None)
    if not (OUT/'export/animated.glb').exists():
        result=export_skeletal(s,GLB,OUT/'candidate.bvh',OUT/'export',preview=False,bake_npz=OUT/'export/bake.npz',log_dir=OUT/'export/logs')
        save(OUT/'export/export.json',result)
    if not (OUT/'export/quality/report.json').exists():
        check_export(s,RIG,{'glb':str(OUT/'export/animated.glb')},OUT/'export/quality',frames=120,fps=24,playback='one-shot',expected=OUT/'export/bake.npz',baseline=OUT/'baseline.bvh')
    if not (OUT/'export/quality/glb_subframes.npz').exists():
        run_script(s,'bake_vertices',input=str(OUT/'export/animated.glb'),out=str(OUT/'export/quality/glb_subframes.npz'),start=4,end=480,fps=96,log_path=OUT/'export/quality/glb_subframes.log')


def audit():
    protocol=verify();rig,cam,_,_=read_inputs();m=Model(rig,cam)
    assert digest(OUT/'baseline.npz')==digest(PREVIOUS/'candidate.npz')
    z=np.load(OUT/'candidate.npz');motion=bvh.load(OUT/'candidate.bvh');P,R=bvh.forward_kinematics(motion)
    ids=[motion.index(n)for n in rig.bone_names];ep=float(abs(P[:,ids]-z['position']).max());er=float(abs(R[:,ids]-z['R']).max())
    assert ep<1e-5 and er<1e-6
    original=vcache.load(OUT/'export/bake.npz');reimport=vcache.load(OUT/'export/quality/glb_reimport.npz')
    model=np.load(OUT/'candidate_mesh.npz');cache=dict(verts=model['verts'],faces=model['faces'],fps=24,up='z')
    e,kind=roundtrip_errors(original,cache);rt,rt_kind=roundtrip_errors(reimport,original)
    assert e is not None and e.max()<1e-5 and rt is not None and rt.max()<1e-5
    exported=vcache.load(OUT/'export/quality/glb_subframes.npz');sub=np.load(OUT/'subframes.npz')
    assert len(exported['verts'])==len(sub['times'])==477
    coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
    differences=[];expected_floor=[]
    # Compare every triangle corner in bounded chunks. This also checks imported
    # glTF timing (first key at 1/24 s, thus frame 4 in the 96 FPS scene).
    for a in range(0,477,24):
        G=sub['R'][a:a+24];P=sub['position'][a:a+24]
        v=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',rig.weights,P)
        actual=vcache.to_zup(exported['verts'][a:a+24],exported['up'])
        d=np.linalg.norm(actual[:,exported['faces']]-v[:,rig.faces],axis=-1).reshape(len(v),-1).max(1)
        differences.extend(d.tolist());expected_floor.extend(v[...,2].min(1).tolist())
    dif=np.asarray(differences);key=dif[::4];assert key.max()<1e-5
    actual=vcache.to_zup(exported['verts'],exported['up']);floor=rig.verts_arm[:,2].min()
    subreport=dict(samples=477,fps=96,curve_vs_export_max=float(dif.max()),curve_vs_export_mean_of_frame_max=float(dif.mean()),
       sampled_key_max_error=float(key.max()),continuous_full_mesh_penetration_max=float(np.maximum(0,floor-np.array(expected_floor)).max()),
       exported_full_mesh_penetration_max=float(np.maximum(0,floor-actual[...,2]).max()),
       interpretation='Between-key differences measure curve-versus-glTF interpolation, not export corruption. Integer keys must roundtrip. No target-engine playback observed.')
    support={}
    for name in ['baseline','candidate']:
        zz=np.load(OUT/(name+'.npz'));v=np.load(OUT/(name+'_mesh.npz'))['verts']
        h=v[56:,m.belly_vertices,2].min(1)-floor
        support[name]=dict(belly_height_mean_abs=float(abs(h).mean()),belly_height_max_abs=float(abs(h).max()),
             waist_front_down_dot_mean=float(zz['R'][56:,9,2,1].mean()),worst_penetration_frame=int(v[...,2].min(1).argmin()))
    timings={}
    for name in ['comparison','comparison_slow','comparison_other_views','comparison_other_views_slow','skeleton','skeleton_slow']:
        cap=cv2.VideoCapture(str(OUT/(name+'.mp4')));fps=cap.get(cv2.CAP_PROP_FPS);count=0
        while cap.read()[0]:count+=1
        assert count==120 and abs(fps-(8 if 'slow'in name else 24))<1e-6
        timings[name]=dict(frames=count,fps=fps,seconds=count/fps)
    render=json.loads((OUT/'blender_render_audit.json').read_text());params=dict(render['source_camera'])
    params['matrix_world']=render['orthogonal_matrix'];params['lens_mm']=render['orthogonal_lens_mm'];cam=PinholeCamera.from_blender(params)
    bounds=[]
    for name in ['baseline','candidate']:
        v=np.load(OUT/(name+'_mesh.npz'))['verts'];uv=cam.project(v.reshape(-1,3))
        bounds.append(dict(variant=name,min_px=uv.min(0).tolist(),max_px=uv.max(0).tolist()))
        assert (uv.min(0)>0).all() and (uv.max(0)<[1280,720]).all()
    report=dict(immutable_inputs_verified=True,bvh_joint_max=ep,bvh_rotation_max=er,model_vs_blender_max=float(e.max()),
       model_vs_blender_comparison=kind,glb_roundtrip_max=float(rt.max()),glb_comparison=rt_kind,
       subframes=subreport,body_support=support,video_timings=timings,orthogonal_bounds=bounds)
    save(OUT/'validation.json',report)
    metrics=json.loads((OUT/'metrics.json').read_text());known=json.loads((OUT/'known_metrics.json').read_text())
    files=['protocol.json','annotations.json','body_support.json','candidate.npz','candidate.bvh','baseline.npz','metrics.json',
           'known_metrics.json','validation.json','comparison.mp4','comparison_other_views.mp4','comparison_slow.mp4',
           'mesh_review_phases.jpg','source_mesh_phases.jpg','export/animated.glb','export/quality/report.json']
    save(OUT/'review.json',dict(reviewer='Codex agent',date='2026-09-12',artifact_hashes={n:digest(OUT/n)for n in files},
       input_hashes=protocol['hashes'],status='rejected',
       decision='Retain as a useful experimental solver improvement; reject delivery because the pre-impact reach/body pose and floor penetration regress, hidden depth and skin remain unqualified.',
       stages=dict(skeleton='needs_review; final dip removed, reaching pose still wrong',contacts='rejected for delivery; belly supported but penetration/slip remain',
                   deformation='needs_review; unchanged unqualified binding',ending='accepted for imposed settled finish',
                   export_roundtrip='accepted technically',target_engine='not_checked',generalization='not_checked'),
       review_scope='Agent inspected source grids, skeleton phases, original-material source/previous/new comparisons and orthogonal mesh phases. Normal/slow files decoded; continuous and target-engine playback not observed.',
       ending_assumption='Curve is explicitly constant from source frame 90; this is not learned terminal-state detection.',
       known_control_limit='Average 3D reconstruction improves but hidden-leg mean error regresses; no claim of monocular depth recovery.',
       user_acceptance=None))
    save(OUT/'summary.json',dict(status='rejected',technical_status='needs_review',export={},candidate_export={'glb':str(OUT/'export/animated.glb')},
       comparison=str(OUT/'comparison.mp4'),review=str(OUT/'review.json'),
       heldout_mean_improvement_fraction=1-metrics['candidate']['heldout']['mean_px']/metrics['baseline']['heldout']['mean_px'],
       heldout_max_improvement_fraction=1-metrics['candidate']['heldout']['max_px']/metrics['baseline']['heldout']['max_px'],
       known_3d_mean_improvement_fraction=1-known['curve']['joint_mean']/known['prior']['joint_mean'],
       gpu_inference_reran=False,rigging_reran=False,default_promoted=False))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]in ['package','export','audit']
    globals()[sys.argv[1]]()
