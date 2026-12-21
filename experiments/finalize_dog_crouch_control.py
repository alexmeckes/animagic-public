"""Validate frozen controls and exported replay, then attach a bounded agent review."""
from pathlib import Path
import json,shutil,subprocess,sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dog_crouch_control import ROOT,OUT,CAL,BASE,read,save,sha,load_rig
from validate_skintokens_calibration import glb,images

assert not (OUT/'workflow-review.json').exists(),'Preserve completed review'
for protocol in [OUT/'protocol.json',OUT/'limb_observations/protocol.json',OUT/'hop_elbow_bounds/protocol.json']:
    for path,digest in read(protocol)['hashes'].items():assert sha(ROOT/path)==digest,path
truth=np.load(OUT/'truth.npz');r=load_rig(CAL/'rig_data.npz')
assert sha(OUT/'truth.npz')==read(OUT/'truth-review.json')['truth_sha256']
for name in ['original_bounds','front_elbow_bounds','limb_observations','hop_elbow_bounds']:
    for suffix in ['', 'orientation']:
        p=OUT/name/suffix;f=read(p/'fit-protocol.json')
        for key,file in [('annotations','annotations.json'),('rig','rig_data.npz'),('rest','rest.npz')]:
            assert sha(p/file)==f['frozen'][key],(name,suffix,key)
        assert sha(OUT/name/'executed-fit.py')==f['frozen']['script']
        if suffix:
            assert sha(OUT/name/'motion.npz')==f['frozen']['previous_motion']
            assert sha(p/'orientation-evidence.json')==f['frozen']['orientation_evidence']
        assert sha(p/'rig_data.npz')==sha(CAL/'rig_data.npz')
        motion=np.load(p/'motion.npz')
        lengths=np.linalg.norm(motion['position'][:,1:]-motion['position'][:,r.parents[1:]],axis=-1)
        rest=np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1)
        assert abs(lengths-rest).max()<1e-8
        lo=np.deg2rad(f['joint_bounds_degrees']['lower']);hi=np.deg2rad(f['joint_bounds_degrees']['upper'])
        assert np.all(motion['angles']>=lo-1e-8) and np.all(motion['angles']<=hi+1e-8)
for name in ['front_elbow_bounds','limb_observations','hop_elbow_bounds']:
    before=read(OUT/'original_bounds/fit-protocol.json')['joint_bounds_degrees']
    after=read(OUT/name/'fit-protocol.json')['joint_bounds_degrees']
    for key in ['lower','upper']:
        delta=np.array(before[key])!=np.array(after[key])
        assert np.array_equal(np.argwhere(delta),np.array([[4,0],[14,0]]))
for name in ['truth','original_bounds','front_elbow_bounds','limb_observations']:
    assert read(OUT/name/'render-check.json')['maximum_skin_error']<1e-5
hop=OUT/'hop_elbow_bounds/orientation';asset=hop/'dog-turn-hop-structure.glb'
g,_=glb(asset);assert len(g['skins'])==1 and len(g['skins'][0]['joints'])==31 and len(g['animations'])==1
assert not any(p.get('targets') for m in g['meshes'] for p in m['primitives'])
assert images(asset)==images(ROOT/'assets/gen/dog_actionmesh/dog.glb')
duration=max(g['accessors'][s['input']]['max'][0] for a in g['animations'] for s in a['samplers'])
assert abs(duration-4/6)<1e-6
for path in [hop/'roundtrip.json',OUT/'godot-roundtrip.json']:
    d=read(path);assert d['passed'] and d['asset_sha256']==sha(asset)
movies={}
for movie in sorted(OUT.glob('*.mp4')):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(movie)]))['streams'][0]
    assert int(info['nb_read_frames'])==5 and info['avg_frame_rate']==('2/1' if '-slow' in movie.stem else '6/1')
    subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],check=True)
    movies[movie.name]=info
save(OUT/'technical-validation.json',dict(status='passed',input_hashes_verified=True,
    rig_weights_mesh_and_hierarchy_unchanged=True,only_front_elbow_bounds_changed=True,
    bone_lengths_and_bounds_pass=True,actual_blender_armature_control_parity=True,
    skins=1,joints=31,morphs=0,hop_duration_seconds=duration,original_texture_pixels_exact=True,
    godot_headless_parity=read(OUT/'godot-roundtrip.json'),movies=movies,
    limitations='Passing representation and numeric parity does not qualify control pose, real-hop motion, contacts or rendered game-engine playback.'))
scripts=['dog_crouch_control.py','dog_crouch_limb_observations.py','dog_hop_elbow_bounds.py',
         'render_dog_crouch_control.py','assess_dog_crouch_control.py','package_dog_crouch_control.py',
         'finalize_dog_crouch_control.py']
folder=OUT/'scripts';folder.mkdir(exist_ok=False)
for name in scripts:shutil.copyfile(ROOT/'experiments'/name,folder/name)
# Preserve the exact preparation source from before the indexing/runtime fix.
code=(ROOT/'experiments/dog_crouch_control.py').read_text()
code=code.replace('forward=-rot[:,[15,5,24,29]][:,:,:,1]', 'forward=-rot[:,[15,5,24,29],:,1]')
block="""            if (folder/'motion.npz').exists():
                # Resume only unfinished stages; do not rerun a completed fit.
                fp=read(folder/'fit-protocol.json')
                assert sha(folder/'annotations.json')==fp['frozen']['annotations']
                assert sha(folder/'rig_data.npz')==fp['frozen']['rig']
                continue
"""
assert block in code;code=code.replace(block,'');initial=folder/'executed-initial-prepare.py';initial.write_text(code)
assert sha(initial)==read(OUT/'protocol-initial.json')['hashes']['experiments/dog_crouch_control.py']
artifacts=[]
for p in OUT.rglob('*'):
    if p.is_file() and not p.is_symlink() and '.godot' not in p.parts and p.suffix in ['.json','.npz','.py','.gd','.godot','.glb','.blend','.jpg','.mp4','.gif']:
        artifacts.append(p)
artifacts += [ROOT/'docs/reviews/dog-crouch-control.md']
review=dict(date='2026-09-18',reviewer='Codex agent',user_acceptance=None,
    summary=dict(technical_status='passed',status='rejected',export=False,
        retained='Known-pose diagnostic establishes range and observation defects; real-hop replay remains rejected.'),
    stages=dict(
        rig=dict(status='accepted',scope='Preservation only',reason='Same calibrated 31-bone SkinTokens rig; no weight, pivot, mesh or hierarchy edits.'),
        control=dict(status='needs_review',reason='Six intermediate image observations plus corrected elbow bounds improve joint RMS to0.364%H. Paw angle11.03deg and neutral drift0.000119 still fail their frozen criteria. Exact synthetic 2D/3D labels include hidden points.'),
        motion=dict(status='rejected',reason='Real hop only receives the elbow-range correction: source p95 remains48.14px; landing compressed; extra source observations not yet supplied.'),
        deformation=dict(status='rejected',reason='Real-hop regional strain worsens beyond comparison allowance in seven regions despite less final front-paw tilt.'),
        engine=dict(status='accepted',scope='Numeric headless parity',reason='Blender/Godot reimport at41timestamps60fps pass; actual exported original mesh,31bones,zero morphs. No rendered engine playback.'),
        visual=dict(status='rejected',reason='Agent reviewed allfive control poses opposite view anddeepest source comparison; allfive hop poses source/opposite andfull-size landing. Synthetic recovery much closer; real landing still wrong. Ordered-frame inspection, not independent real-time playback.'),
        contact_and_full_action=dict(status='not_checked',reason='No full clip, collision, source floor, support trajectory or loop qualification.')),
    next_step='Keep SkinTokens rig and calibrated skin frozen; add reviewed visible intermediate-limb observations to the AI source with confidence/occlusion, then separately test support-aware fitting and explicit known boundaries.',
    cloud_gpu_calls=0,new_skintokens_calls=0,
    artifacts={str(p.relative_to(ROOT)):sha(p) for p in artifacts})
save(OUT/'workflow-review.json',review)
assert all(sha(ROOT/p)==h for p,h in read(OUT/'workflow-review.json')['artifacts'].items())
print('Validated',len(movies),'videos and',len(artifacts),'artifact hashes; motion remains rejected.')
