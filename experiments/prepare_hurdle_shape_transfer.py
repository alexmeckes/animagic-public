"""Freeze the endorsed hurdle recovery for original-dog dense transfer.

No new inference; the original registration targets are reused, while recovered
landmarks must be reviewed on the new anchor before transfer.
"""
from pathlib import Path
import hashlib,json,shutil,time
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape'
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer'
ORIGINAL=ROOT/'experiments/out/dog_actionmesh_jump'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False);(OUT/'output').mkdir();(OUT/'executed-scripts').mkdir()
 inputs={}
 for name in ['original-mesh.npz','original-dog.glb','target-landmarks.json','model-preflight.json']:
  shutil.copy2(ORIGINAL/name,OUT/name);inputs[str((ORIGINAL/name).relative_to(ROOT))]=sha(ORIGINAL/name)
 shutil.copy2(ROOT/'assets/gen/dog_actionmesh/dog.glb',OUT/'original-generated.glb')
 inputs['assets/gen/dog_actionmesh/dog.glb']=sha(OUT/'original-generated.glb')
 for name in ['deformations_vertices.npy','deformations_faces.npy']:
  p=SOURCE/'shape/output'/name;shutil.copy2(p,OUT/'output'/name);inputs[str(p.relative_to(ROOT))]=sha(p)
 for name in ['input-provenance.json','source.mp4','image-space-trajectory.json']:
  shutil.copy2(SOURCE/name,OUT/name);inputs[str((SOURCE/name).relative_to(ROOT))]=sha(SOURCE/name)
 shutil.copy2(SOURCE/'workflow-review.json',OUT/'recovery-review.json')
 stages=['prepare_dog_jump_landmark_views','annotate_dog_jump_registration','transfer_dog_jump_dense','render_dog_jump_dense']
 for stage in stages:
  p=ROOT/'experiments'/f'{stage}.py';text=p.read_text().replace('ROOT=Path(__file__).resolve().parents[1]',f'ROOT=Path({str(ROOT)!r})').replace('dog_actionmesh_jump','dog_actionmesh_hurdle_shape_transfer')
  if stage=='render_dog_jump_dense':
   text=text.replace("ROOT/'assets/gen/dog_actionmesh/dog.glb'","OUT.parent/'original-generated.glb'")
   text=text.replace("('opposite',(-1,0,.18))]","('opposite',(-1,0,.18)),('quarter',(1,-.45,.25))]")
  (OUT/'executed-scripts'/p.name).write_text(text)
 (OUT/'protocol.json').write_text(json.dumps(dict(created=time.time(),motion_path='novel-motion video reconstruction',hypothesis='Frozen local patch rotations and edge reconstruction transfer the endorsed shape-preserved recovery to the original textured dog.',source_user_feedback=dict(text='Nice thats very good. Lets transfer it now ?',scope='Endorsement of shown shape-preserved recovery; authorization to transfer, not acceptance of a yet-unseen transfer.',preview_sha256=sha(SOURCE/'comparison-x.gif')),parameters='Unchanged dog-jump transfer: 64-vertex patches, lambda .25, original UV seam restoration; new anchor registration reviewed separately.',inputs=inputs,services=dict(new_gpu_runs=0,skintokens_inferences=0,typesafe_calls=0),limitations=['Relative-to-opening motion transfer; keeps original starting shape.','Dense morph targets, no bone rig.','Image-space travel removed upstream; no world jump trajectory restored.','Upstream tail pose and late handoff remain imperfect.','No contact or engine qualification.']),indent=2)+'\n')
if __name__=='__main__':main()
