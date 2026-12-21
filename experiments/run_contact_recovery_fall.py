"""Run the optional recovery stage with verified cached inference and new export."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.workspace import Workspace,slugify,Manifest
from animagic.mocap_pipeline import run_mocap_concept
from animagic.measurements import digest
OUT=ROOT/'experiments/out/salvage_contact_recovery'
BASE=ROOT/'runs/salvage-conditioned-tumble/concepts/natural-fall-shared-measurement-gates--side--mocapanything--one-shot'
name='salvage-conditioned-tumble';concept='Natural fall bounded contact recovery'


def main():
    assert json.loads((OUT/'known-metrics.json').read_text())['passed']
    assert not (OUT/'result.json').exists()
    old=json.loads((BASE/'manifest.json').read_text())
    cfg=dict(old['meta']['settings']['mocap'],contact_recovery=str(OUT/'fall-profile.json'))
    cp=OUT/'mocap.json';cp.write_text(json.dumps(cfg,indent=2)+'\n')
    measure=json.loads(Path(old['meta']['measurement_profile']).read_text())
    measure.update(frames=120,fps=24)
    measure['assumptions'] += ['After explicit contact/root recovery; same original character and source.477actual exported samples.']
    mp=OUT/'measurements.json';mp.write_text(json.dumps(measure,indent=2)+'\n')
    settings=Settings(mocap_config=cp,measurement_profile=mp,allow_unqualified_rig=True)
    slug=slugify(concept)+'--side--mocapanything--one-shot'
    cdir=Workspace(settings).concept_dir(name,slug).resolve();cdir.mkdir(parents=True,exist_ok=False)
    # Reuse completed immutable attempts. cached_stage still checks each full
    # contract and every saved output hash; no bypass of stage validation.
    man=Manifest(cdir/'manifest.json')
    for stage in ['inputs','features','predict','decode']:
        man.done(stage,old['stages'][stage]['outputs'])
    source=Path(cfg['conditioning_video']).parents[1]/'salvage_goofy_fall/reference.mp4'
    source=ROOT/'experiments/out/salvage_goofy_fall/reference.mp4'
    result=run_mocap_concept(settings,name,concept,source_video=source,view='side',playback='one-shot')
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    new=json.loads((cdir/'manifest.json').read_text())
    same={stage:new['stages'][stage]['outputs']['directory']==old['stages'][stage]['outputs']['directory'] for stage in ['inputs','features','predict','decode']}
    assert all(same.values()),same
    (OUT/'pipeline-validation.json').write_text(json.dumps(dict(cached_stages_reused=same,new_stage=new['stages']['recover']['outputs']['directory'],
        stage_order='decode -> recover -> skeletal -> quality',quality=result['quality'],export_approved=bool(result['export']),
        profile_sha256=digest(OUT/'fall-profile.json')),indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
