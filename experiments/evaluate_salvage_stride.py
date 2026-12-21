"""Ground-align, export and inspect the complete Salvage stride candidate."""
import json
import argparse
from pathlib import Path
import numpy as np

from animagic import bvh, vcache
from animagic.blender_runner import run_script
from animagic.camera import PinholeCamera
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.cleanup import motion_vertices
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export, evaluate_mesh, sha256
from animagic.stages.track import load_tracks
from experiments.solve_salvage_stride import OUT as RAW, SKIN, SOURCE, dump
from experiments.repair_salvage_skin import strain_report

OUT=RAW/'grounded'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rig=load_rig(SKIN/'rig_data.npz');original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    diag=float(np.linalg.norm(np.ptp(rig.verts_world,axis=0)));floor=rig.verts_world[:,2].min()
    dense=vcache.load(RAW/'motion_144.npz')['verts']
    lift=max(0.,float(floor+.00035*diag-dense[:,:,2].min()))
    s=np.load(RAW/'solve_72.npz');R=s['R'];t=s['t'].copy();t[:,:,2]+=lift
    np.savez_compressed(OUT/'solve.npz',R=R,t=t,fps=72)
    bvh.write(build_bvh(rig,np.r_[R,R[:1]],np.r_[t,t[:1]],72),OUT/'run.bvh')
    export_skeletal(Settings(),SKIN/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    q=check_export(Settings(),SKIN/'rig_data.npz',{'glb':str(OUT/'animated.glb')},OUT/'quality',frames=85,fps=72,playback='loop',expected=OUT/'bake.npz',first_frame=0)
    run_script(Settings(),'bake_vertices',input=str(OUT/'animated.glb'),out=str(OUT/'subframes.npz'),start=0,end=168,fps=144,log_path=OUT/'subframes.log')
    sub=evaluate_mesh(rig,vcache.load(OUT/'subframes.npz'),playback='loop');dump(OUT/'subframe_quality.json',sub)
    camera_path=Path('runs/salvage-pear/rig/turnaround/cameras.json')
    cam=PinholeCamera.from_blender(json.loads(camera_path.read_text())['cameras']['side_high'])
    tracks=load_tracks(next(Path('runs/salvage-pear/concepts').glob('*/track/clip_00/tracks.npz')))
    actual={label:vcache.load(path/'quality/glb_reimport.npz')['verts'][:-1] for label,path in [('before',SOURCE),('candidate',OUT)]}
    metadata=json.loads((RAW/'result.json').read_text());belt=metadata['belt_speed'];metrics={}
    for label,v in actual.items():
        px=np.stack([cam.project(frame[tracks['vert_idx']]) for frame in v[::3]])
        err=np.linalg.norm(px-tracks['tracks'][114:142],axis=-1)
        mask=(tracks['visibility'][114:142]>=.5)&tracks['observation_mask'][114:142]
        contacts=[];per_leg=[]
        for j,side in enumerate('LR'):
            foot=rig.bone_names.index(side+'_Foot')
            ids=np.flatnonzero((rig.weights[:,foot]>.7)&(rig.verts_world[:,2]<floor+.008*diag))
            center=v[:,ids].mean(1);vel=(np.roll(center,-1,axis=0)-center)*72
            distance=(np.arange(84)/3-metadata['stance_centers_source_phase'][j]+14)%28-14
            core=(np.abs(distance)<=3)&(np.abs(np.roll(distance,-1))<=3)
            contacts.append({'side':side,'travel_compensated_slip_pct_diag_s':float(np.linalg.norm(vel[core,:2]-[0,belt],axis=1).max()/diag*100),
                'sole_height_spread_pct_diag':float(np.ptp(v[:,ids,2],axis=1)[core].max()/diag*100),
                'sole_lowest_height_pct_diag':float((v[:,ids,2].min(1)[core]-floor).min()/diag*100)})
            bones={rig.bone_names.index(side+'_Thigh')}
            for b,p in enumerate(rig.parents):
                if p in bones:bones.add(b)
            cols=np.isin(original.weights[tracks['vert_idx']].argmax(1),list(bones))
            per_leg.append({'side':side,'median_trusted_reprojection_px':float(np.median(err[mask&cols[None]]))})
        quality=json.loads(((SOURCE if label=='before' else OUT)/'quality/report.json').read_text())['artifacts']['glb']
        metrics[label]={'strain_original_regions':strain_report(original,v),'contact_diagnostics':contacts,
            'trusted_reprojection_median_px':float(np.median(err[mask])),'leg_reprojection':per_leg,
            'floor_peak_pct_diag':quality['checks']['ground_penetration']['peak'],
            'acceleration_peak_pct_diag_s2':quality['checks']['abrupt_acceleration_pct_diag_per_second2']['peak']}
    before=np.load(SOURCE/'solve.npz');editable=[rig.bone_names.index(side+'_'+p) for side in 'LR' for p in ['Thigh','Calf','Foot']]
    # Descendant helper rotations follow changed parents, but upper-body bone
    # rotations must match the fixed input action exactly within numeric error.
    upper=[b for b,n in enumerate(rig.bone_names) if n in ['Root','Hip','Waist','Spine01','Spine02','Head','L_Upperarm','R_Upperarm']]
    report={'status':'needs_review','metrics':metrics,'constant_ground_alignment_model_units':lift,
        'ground_alignment':'One constant vertical translation for every bone at every frame, based on dense continuous controls. No frame-dependent floor envelope.',
        'upper_body_rotation_max_error':float(np.abs(R[:,upper]-before['R'][:,upper]).max()),
        'export_quality':str(q['report']),'subframe_quality':str(OUT/'subframe_quality.json'),'subframe_status':sub['status'],
        'input_hashes':metadata['input_hashes'],'full_stride_controls':str(RAW/'controls.npz'),
        'scope':'Salvage full-stride motion candidate; original repaired rig and skin unchanged.',
        'limitations':['No game integration or universal solver-default promotion.','Inferred contacts and belt speed; stationary-world slip gate remains separate.','Requires visual and deformation review.']}
    dump(OUT/'result.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,default=RAW)
    args=parser.parse_args();RAW=args.raw;OUT=RAW/'grounded';main()
