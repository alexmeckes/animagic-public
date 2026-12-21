"""One evidence-driven follow-up: add intermediate limb joints in image space."""
from pathlib import Path
import json,shutil,subprocess,sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dog_crouch_control import ROOT,OUT,CAL,BASE,read,save,sha,write_fitter

P=OUT/'limb_observations'
assert not P.exists(),'Preserve completed follow-up'
P.mkdir();(P/'orientation').mkdir()
truth=np.load(OUT/'truth.npz');camera=read(BASE/'camera.json');reg=read(BASE/'registration.json')
added={'front_left_elbow':14,'front_right_elbow':4,'hind_left_knee':22,'hind_right_knee':27,
       'hind_left_hock':23,'hind_right_hock':28}
ann=read(OUT/'annotations.json');original_names=list(ann['names']);ann['names']+=list(added)
for i,row in enumerate(ann['frames']):
    for name,joint in added.items():
        xyz=truth['position'][i,joint]*reg['scale']+reg['offset']
        uv=xyz@np.array(camera['matrix']).T*camera['scale']+camera['shift']
        row['landmarks'].append(dict(name=name,source_xy=uv.tolist(),source_weight=1.,
            source_evidence='Exact synthetic 2D joint projection; includes hidden labels for diagnostic control.',
            shape_xyz=None,shape_weight=0.,shape_evidence='No intermediate-joint 3D target supplied to recovery.'))
for folder in [P,P/'orientation']:
    save(folder/'annotations.json',ann)
    for name in ['orientation-evidence.json','rest.npz','registration.json']:
        shutil.copyfile(OUT/'front_elbow_bounds'/name,folder/name)
    (folder/'rig_data.npz').symlink_to(CAL/'rig_data.npz')
write_fitter(P,True)
file=P/'executed-fit.py';code=file.read_text()
replacement={0:0,1:2,2:8,**{len(original_names)+i:j for i,j in enumerate(added.values())}}
code=code.replace('joint_markers={0:0,1:2,2:8}',f'joint_markers={replacement!r}')
file.write_text(code)
save(P/'protocol.json',dict(
    hypothesis='Paw and torso locations admit different internal bends. Intermediate joint image observations should disambiguate the same known crouch under the corrected front-elbow bounds.',
    changed='Add six 2D joint observations only. No new intermediate 3D evidence, contacts, different rig or optimization policy.',
    new_evidence='Corrected-bound control still has about5cm hind knee/hock error with nearly correct paw centers.',
    added_joints=added,budget='Same120+320 then320 iterations; one run.',
    thresholds=read(OUT/'protocol.json')['gates'],
    limitations='Oracle joint identities and projections including occluded joints; demonstrates evidence requirements, not a detector or AI-video success.',
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [file,Path(__file__),CAL/'rig_data.npz',OUT/'metrics.json',OUT/'truth.npz',P/'annotations.json']}))
for args,folder in [([],P),(['--orientation'],P/'orientation')]:
    with (folder/'fit.log').open('w') as log:
        subprocess.run([sys.executable,str(file),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
print('Completed intermediate-joint image evidence control.')
