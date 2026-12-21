"""Reuse frozen dog-jump stages for a named new action; preserve executed source.

Copies a stage into the case's executed-scripts folder, changing only case paths
and human-readable jump labels. Original scripts and experiments are untouched.
"""
from pathlib import Path
import argparse,subprocess,sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
STAGES={
'mask':'prepare_dog_jump_input.py','raw':'render_dog_jump_raw.py',
'landmark_views':'prepare_dog_jump_landmark_views.py','annotate':'annotate_dog_jump_registration.py',
'dense':'transfer_dog_jump_dense.py','render_dense':'render_dog_jump_dense.py',
'fit':'fit_dog_jump_skeleton.py','render_rig':'render_dog_jump_skeleton.py',
'validate_rig':'validate_dog_jump_skeleton.py','preview':'render_dog_jump_preview.py',
'package':'package_dog_jump.py','sheets':'review_dog_jump_sheets.py'}
BLENDER={'raw','landmark_views','render_dense','render_rig','validate_rig','preview'}
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=STAGES);p.add_argument('--case',default='bow',choices=['bow','bow_ground','hurdle','hurdle_endframe','hurdle_centered','hurdle_foreground']);a,extra=p.parse_known_args();a.extra=extra
 out=ROOT/f'experiments/out/dog_actionmesh_{a.case}';folder=out/'executed-scripts';folder.mkdir(exist_ok=True)
 source=ROOT/'experiments'/STAGES[a.stage];text=source.read_text()
 text=text.replace('Path(__file__).resolve().parents[1]', 'Path('+repr(str(ROOT))+')')
 # The original expression yields a Path. Keep that contract in executed scripts.
 text=text.replace('ROOT='+repr(str(ROOT)), 'ROOT=Path('+repr(str(ROOT))+')')
 text=text.replace('dog_actionmesh_jump',f'dog_actionmesh_{a.case}')
 text=text.replace('dog-skintokens-jump','dog-skintokens-'+a.case)
 label='hurdle leap' if a.case.startswith('hurdle') else 'play bow'
 text=text.replace('jump',label).replace('JUMP',label.upper())
 target=folder/(a.stage+'.py')
 if target.exists():assert target.read_text()==text,'Executed stage source changed; preserve it'
 else:target.write_text(text)
 manifest=dict(source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executed_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),case=a.case,policy='Only case paths, ROOT resolution and jump labels adapted; solver settings unchanged.')
 (folder/(a.stage+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
 cmd=['/Applications/Blender.app/Contents/MacOS/Blender','--background','--python',str(target),'--'] if a.stage in BLENDER else [str(ROOT/('experiments/out/salvage_mocapanything/venv/bin/python' if a.stage=='mask' else '.venv/bin/python')),str(target)]
 subprocess.run(cmd+a.extra,check=True,cwd=ROOT)
if __name__=='__main__':main()
