"""Artifact integrity, fixed skeleton, skin distortion and actual export checks."""
from pathlib import Path
import io,json,hashlib,struct,subprocess,sys
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from animagic.rig import load_rig
B=R/'experiments/out/dog_turn_hop_structure';P=B/'orientation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def glb(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def images(path):
 g,b=glb(path);out=[]
 for im in g.get('images',[]):
  v=g['bufferViews'][im['bufferView']];start=v.get('byteOffset',0);a=np.array(Image.open(io.BytesIO(b[start:start+v['byteLength']])).convert('RGBA'));out.append(dict(shape=list(a.shape),pixels=hashlib.sha256(a.tobytes()).hexdigest()))
 return out
pr=read(B/'protocol.json');assert all(sha(R/n)==h for n,h in pr['frozen_inputs'].items())
assert sha(B/'executed-first-fit.py')==read(B/'fit-protocol.json')['frozen']['script']
fp=read(P/'fit-protocol.json')
for name,path in [('annotations',P/'annotations.json'),('rig',P/'rig_data.npz'),('rest',P/'rest.npz'),('script',R/'experiments/fit_turn_hop_structure.py'),('previous_motion',B/'motion.npz'),('orientation_evidence',P/'orientation-evidence.json')]:assert sha(path)==fp['frozen'][name]
rig=load_rig(P/'rig_data.npz');rest=rig.verts_world;faces=rig.faces;H=float(np.ptp(rest[:,2]));edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);lens=np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1);area0=np.linalg.norm(np.cross(rest[faces[:,1]]-rest[faces[:,0]],rest[faces[:,2]]-rest[faces[:,0]]),axis=1)/2
regions=dict(np.load(P/'marker-regions.npz'));regions['whole']=np.ones(len(rest),bool);regions['belly']=(abs(rest[:,0])<.08)&(rest[:,1]>-.1)&(rest[:,1]<.20)&(rest[:,2]<.24)
for side,sgn in [('left',1),('right',-1)]:
 for part,ytest,zmax in [('front',rest[:,1]<-.08,.14),('hind',rest[:,1]>.15,.17)]:
  regions[f'{part}_{side}_collar']=(rest[:,0]*sgn>.025)&ytest&(rest[:,2]>.035)&(rest[:,2]<zmax)
metrics={}
for label,folder in [('first',B),('orientation',P)]:
 z=np.load(folder/'evaluated.npz');v=z['vertices'];q=np.load(folder/'motion.npz');assert v.shape==(5,len(rest),3) and np.isfinite(v).all();assert np.array_equal(z['faces'],faces)
 lo=np.deg2rad(np.array(read(folder/'fit-protocol.json')['joint_bounds_degrees']['lower']));hi=np.deg2rad(np.array(read(folder/'fit-protocol.json')['joint_bounds_degrees']['upper']));assert np.all(q['angles']>=lo-1e-8) and np.all(q['angles']<=hi+1e-8)
 pos=q['position'];length=np.linalg.norm(pos[:,1:]-pos[:,rig.parents[1:]],axis=-1);assert np.max(abs(length-np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=1)))<1e-8
 ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/np.maximum(lens,1e-12);area=np.linalg.norm(np.cross(v[:,faces[:,1]]-v[:,faces[:,0]],v[:,faces[:,2]]-v[:,faces[:,0]]),axis=-1)/2
 rr={}
 for name,mask in regions.items():
  ee=mask[edges].all(1)&(lens>1e-6);ff=mask[faces].all(1)&(area0>1e-10)
  if not ee.any() or not ff.any():continue
  rr[name]=[dict(frame=i+15,edge_ratio_p95=float(np.percentile(ratio[i,ee],95)),edge_over2_fraction=float((ratio[i,ee]>2).mean()),edge_below_half_fraction=float((ratio[i,ee]<.5).mean()),collapsed_triangle_fraction=float((area[i,ff]/area0[ff]<.1).mean())) for i in range(5)]
 cam=np.array(read(folder/'camera.json')['matrix']);back=np.cross(cam[0],-cam[1]);facing=(-q['R'][:,8,:,1])@back;feet=q['R'][:,[15,5,24,29]];sole=np.rad2deg(np.arccos(np.clip(feet[:,:,2,2],-1,1)))
 metrics[label]=dict(regions=rr,head_facing_toward_camera=facing.tolist(),sole_tilt_degrees=sole.tolist(),source_visible_p95_pixels=read(folder/'fit-metrics.json')['source_visible_p95_pixels'])
asset=P/'dog-turn-hop-structure.glb';g,b=glb(asset);assert len(g['skins'])==1 and len(g['skins'][0]['joints'])==31 and len(g['animations'])==1
assert not any(p.get('targets') for m in g['meshes'] for p in m['primitives'])
duration=max(g['accessors'][s['input']]['max'][0] for a in g['animations'] for s in a['samplers']);assert abs(duration-4/6)<1e-6
roundtrip=read(P/'roundtrip.json');assert roundtrip['passed'] and roundtrip['asset_sha256']==sha(asset) and roundtrip['bone_length_max_variation']<1e-5
original_images=images(R/'assets/gen/dog_actionmesh/dog.glb');export_images=images(asset);assert original_images==export_images
movies={}
for view in ['source','opposite','quarter']:
 for suffix,fps in [('', '6/1'),('-slow','2/1')]:
  movie=P/f'comparison-{view}{suffix}.mp4';info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(movie)]))['streams'][0];assert int(info['nb_read_frames'])==5 and info['avg_frame_rate']==fps
  subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],check=True);movies[view+suffix]=info
out=dict(status='technical_checks_passed_visual_review_separate',frozen_originals_unchanged=True,fit_input_hashes_pass=True,bone_lengths_and_joint_bounds_pass=True,skins=1,joints=31,morphs=0,animations=1,duration_seconds=duration,export_sha256=sha(asset),texture_pixels_exact=True,texture_images=export_images,roundtrip=roundtrip,metrics=metrics,movies=movies,cloud_gpu_calls=0,new_skintokens_calls=0,limitations='Agent landmarks are fit data, not held-out truth. Source camera approximate; missing paws remain unobserved. No floor/contact/collision/full-sequence/loop/target-engine or automatic landmark generalization qualification.')
(P/'validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['metrics','roundtrip','movies','texture_images']},indent=2))
