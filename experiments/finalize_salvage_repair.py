"""Package and report the inspected repair without promoting a failed gate."""
import json
import shutil
from pathlib import Path
import numpy as np

from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.motion_quality import sha256
from experiments.evaluate_skintokens_seams import compare_surface
from experiments.repair_salvage_skin import strain_report, CHAR, MOTION, dump
from experiments.polish_salvage_export import OUT, SKIN


def main():
    rig=load_rig(SKIN/'rig_data.npz');original=load_rig(CHAR/'rig/rig_data.npz')
    cache=vcache.load(OUT/'quality/glb_reimport.npz');v=cache['verts'][:-1];fps=float(cache['fps'])
    report=json.loads((OUT/'quality/report.json').read_text())
    sub=json.loads((OUT/'subframe_quality.json').read_text())
    source=Path('/path/to/home/Documents/ChatGPT/salvage/assets/crew_tripo/crew_pear.glb')
    unchanged=sha256(source)=='f6bb0c87c0f77bbc0391853d8aa962fcfbc1ffb7c647563a00244ef3725d7dc6'
    if not unchanged:raise ValueError('Original Salvage source changed')
    metadata=json.loads((OUT.parent/'final_repair/result.json').read_text());belt=metadata['inferred_belt_speed_model_units_per_second']
    contacts=[]
    for j,side in enumerate('LR'):
        ids=np.flatnonzero((rig.weights[:,rig.bone_names.index(side+'_Foot')]>.7)&(rig.verts_world[:,2]<rig.verts_world[:,2].min()+.008*rig.diag))
        c=v[:,ids].mean(1);velocity=(np.roll(c,-1,axis=0)-c)*fps
        phase=np.arange(len(v))/3;center=[26,13][j]
        distance=(phase-center+14)%28-14
        stance=(np.abs(distance)<=3)&(np.abs(np.roll(distance,-1))<=3)
        slip=np.linalg.norm(velocity[stance,:2]-[0,belt],axis=1)/rig.diag*100
        contacts.append({'side':side,'inferred_stance_center_24fps_phase':center,
            'belt_compensated_slip_max_pct_diag_per_second':float(slip.max()),
            'sole_spread_max_pct_diag_in_inferred_stance':float(np.ptp(v[:,ids,2],axis=1)[stance].max()/rig.diag*100)})
    baseline=vcache.load(MOTION/'quality/glb_reimport.npz')['verts'][114:142]
    skin_preservation=compare_surface(CHAR/'rig/rigged.glb',SKIN/'rigged.glb')
    exact_export_preservation=compare_surface(SKIN/'rigged.glb',OUT/'animated.glb')
    shutil.copyfile(OUT/'animated.glb',OUT/'Salvage_Run.glb')
    scripts=['repair_salvage_skin.py','optimize_salvage_skin.py','repair_salvage_cycle.py','polish_salvage_export.py','render_salvage_repaired.py','finalize_salvage_repair.py']
    authoring=OUT/'authoring';authoring.mkdir(exist_ok=True)
    hashes={}
    for name in scripts:
        p=Path('experiments')/name;shutil.copyfile(p,authoring/name);hashes[name]=sha256(p)
    manifest={'status':'needs_review','source_asset_unchanged':unchanged,
        'source_sha256':sha256(source),'deliverable':str(OUT/'Salvage_Run.glb'),
        'deliverable_sha256':sha256(OUT/'Salvage_Run.glb'),'review':str(OUT/'review/comparison.mp4'),
        'duration_seconds':len(v)/fps,'key_fps':fps,'playback_frames':len(v),'closure_key_not_replayed':True,
        'skin_max_influences':int((rig.weights>0).sum(1).max()),
        'skin_normalization_max_error':float(np.abs(rig.weights.sum(1)-1).max()),
        'skin_patch_surface_preservation':skin_preservation,'actual_export_surface_preservation':exact_export_preservation,
        'before_same_stride_strain':strain_report(original,baseline),'after_strain':strain_report(original,v),
        'inferred_belt_speed_model_units_per_second':belt,
        'inferred_speed_at_1_70m_character_height':belt*1.70/.854004,
        'contact_checks':contacts,'export_failed_checks':report['artifacts']['glb']['failed_checks'],
        'subframe_failed_checks':sub['failed_checks'],'authoring_sha256':hashes,
        'limitations':['Skin weights and motion are repaired for this saved run; other animations need validation on this rig.',
            'In-place forward foot motion must be measured against controller travel; static-world slip gate remains failed.',
            'Local strain and sole spread remain above conservative limits; no production approval or game integration is claimed.']}
    dump(OUT/'manifest.json',manifest)
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
