from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_spatial_guidance'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 val=json.loads((P/'validation.json').read_text());assert val['status']=='passed'
 visual=json.loads((P/'visual-review.json').read_text());assert visual['status'] in ['rejected','needs_review','accepted_for_further_diagnosis'] and visual['user_acceptance'] is None
 for n,h in visual['reviewed_artifact_hashes'].items():assert sha(P/n)==h
 stop=json.loads((P/'gpu-stop.json').read_text());assert stop['status']=='EXITED'
 run=json.loads((P/'run-record.json').read_text())
 files=[p for p in P.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in ['.json','.npz','.npy','.pt','.png','.jpg','.py','.mp4','.gif'] and p.name not in ['workflow-review.json','progress.json']]
 scripts=list((R/'experiments').glob('*turn_hop_spatial*.py'))+[R/'experiments/spatial_field_guidance.py',R/'experiments/check_spatial_field_guidance.py']
 r=dict(summary=dict(technical_status='passed',status=visual['status'],export=False),reviewer='Codex agent',user_acceptance=None,baseline_rejection_preserved=True,default_promotion=False,
  representation='Independent shapes and optional raw tracked meshes; no new rig or game export. SkinTokens retained for eventual delivery.',
  services=dict(stage0_calls=0,stage1_calls=0,spatial_optimizer_steps=sum(x['steps'] for x in run['fit']),stage2_decodes=len(run['stage2_decodes']),skin_predictions=0,rig_fits=0,weight_training=False,gpu_stop=stop),
  visual_review=visual,artifact_hashes={str(p.relative_to(P)):sha(p) for p in files},referenced_artifact_hashes={str(p.relative_to(P)):sha(p) for p in P.rglob('*') if p.is_file() and p.is_symlink()},implementation_hashes={str(p.relative_to(R)):sha(p) for p in scripts})
 (P/'workflow-review.json').write_text(json.dumps(r,indent=2)+'\n')
 for group in ['artifact_hashes','referenced_artifact_hashes']:
  assert all(sha(P/n)==h for n,h in r[group].items())
 print('Sealed',len(files),'artifacts; export remains false.')
if __name__=='__main__':main()
