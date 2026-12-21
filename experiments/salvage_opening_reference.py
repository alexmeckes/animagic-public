"""One phase-limited opening registration; reuses the completed landing solve."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.measurements import digest
from animagic.opening_pose import recover
OUT=ROOT/'experiments/out/salvage_opening_reference'
BASE=ROOT/'experiments/out/salvage_contact_recovery'
CONCEPT='Natural fall with phase limited opening reference'
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
def pin(p):return dict(path=str(p.resolve()),sha256=digest(p))
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')

def prepare():
    r=load_rig(RIG);s=json.loads((BASE/'final-result.json').read_text());old=json.loads((Path(s['dir'])/'manifest.json').read_text())
    ref=OUT/'reference.npz';np.savez(ref,R=np.tile(np.eye(3),(r.n_bones,1,1)),root=r.heads[0],bone_names=r.bone_names)
    p=dict(version=1,rig_sha256=digest(RIG),source=pin(Path(s['candidate_export']['source_video'])),reference=pin(ref),
        reference_image=pin(RIG.parent/'turnaround/side_high.png'),fps=24,frames=120,hold_until=8,release_end=32,check_until=8,
        posture_bones=['Hip','Waist','Spine01','Spine02','Neck','Head'],orientation_limit_deg=12,
        assumptions=['Source opening is matched to the existing neutral reference mesh, in the same fixed camera and heading.',
            'Source is reviewed as a nearly static neutral hold through frame8; anchor that interval and smoothly release to recovered motion by frame32. Timing is manually scoped.',
            'All joints and root participate. Opening hold and transition are reference priors; motion from frame32 remains inferred. Exact rest is not recovered 3D truth.',
            'Frame32 onward preserves the retained fall, including its rejected hands, head and deformation defects.'])
    save(OUT/'opening-profile.json',p)
    save(OUT/'protocol.json',dict(hypothesis='Anchor reviewed static opening to the known reference; release with a quintic blend before reach, preserving later fall exactly.',
        budget='One anchored-hold candidate after rejecting constant-offset registration for18degree opening drift. No fitting sweep. Cached GPU prediction and landing solve. No skin edits.',
        acceptance='Opening core global orientations within12degrees of reviewed neutral through frame8. Later key motion exact, full exported gates retained; inspect opening/transition from two views.',
        inputs={str(RIG):digest(RIG),**{str(Path(old['stages']['recover']['outputs']['motion'])):digest(old['stages']['recover']['outputs']['motion'])}},
        assumptions=p['assumptions']))
    config=dict(old['meta']['settings']['mocap'],opening_pose=str(OUT/'opening-profile.json'))
    save(OUT/'mocap.json',config)
    save(OUT/'measurements.json',json.loads(Path(old['meta']['measurement_profile']).read_text()))
    result=recover(r,RIG,old['stages']['recover']['outputs']['motion'],OUT/'opening-profile.json',OUT/'precheck')
    print(Path(result['diagnostics']).read_text())

def run():
    from animagic.config import Settings
    from animagic.workspace import Workspace,slugify,Manifest
    from animagic.mocap_pipeline import run_mocap_concept
    s=json.loads((BASE/'final-result.json').read_text());old=json.loads((Path(s['dir'])/'manifest.json').read_text())
    settings=Settings(mocap_config=OUT/'mocap.json',measurement_profile=OUT/'measurements.json',allow_unqualified_rig=True)
    name='salvage-conditioned-tumble';concept=CONCEPT
    cdir=Workspace(settings).concept_dir(name,slugify(concept)+'--side--mocapanything--one-shot').resolve();cdir.mkdir(parents=True,exist_ok=False)
    man=Manifest(cdir/'manifest.json')
    for stage in ['inputs','features','predict','decode','recover']:man.done(stage,old['stages'][stage]['outputs'])
    result=run_mocap_concept(settings,name,concept,source_video=Path(s['candidate_export']['source_video']),view='side',playback='one-shot')
    save(OUT/'result.json',result)
    new=json.loads((cdir/'manifest.json').read_text())
    same={stage:new['stages'][stage]['outputs']['directory']==old['stages'][stage]['outputs']['directory'] for stage in ['inputs','features','predict','decode','recover']}
    assert all(same[k] for k in ['inputs','features','predict','decode']),same
    a=np.load(old['stages']['recover']['outputs']['motion']);b=np.load(new['stages']['recover']['outputs']['motion'])
    assert all(np.array_equal(a[k],b[k]) for k in ['R','position'])
    save(OUT/'pipeline-validation.json',dict(cached_stages_reused=same,opening_check=result.get('opening_pose_check'),approved=bool(result['export'])))

if __name__=='__main__':globals()[sys.argv[1]]()
