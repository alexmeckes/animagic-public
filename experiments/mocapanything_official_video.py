"""Official sample: pinned upstream preprocessing with CUDA placement ported to MPS."""
import sys,json,time,importlib.util
from pathlib import Path
import numpy as np,torch,cv2,yaml
from PIL import Image
from transformers import AutoImageProcessor,Dinov2Model
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--precision',choices=['float16','float32'],default='float32');args=parser.parse_args()
out=Path(__file__).resolve().parents[1]/'experiments/out/salvage_mocapanything';work=out/('official' if args.precision=='float16' else 'official/fp32');sys.path.insert(0,str(out/'upstream'))
from inference.video2pose2rot import build_inference_batch
from utils.config_utils import instantiate_from_config
from preprocess.briarmbg import BriaRMBG
from utils import bvh as BVH
from utils.transforms3d import rotation_6d_to_matrix
# Device substitution only. Keep crop, alpha, BRIA, DINO and batch algorithms upstream.
src=(out/'upstream/preprocess/image_process.py').read_text().replace('.cuda()',".to('mps')")
(work/'image_process_mps.py').write_text(src)
spec=importlib.util.spec_from_file_location('official_image_process',work/'image_process_mps.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
torch.set_num_threads(6);torch.manual_seed(42);device='mps'
video=work/'data/inputs/nbg_zoo/Hamster#Hamster-RollAttack_y60.mp4';cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);images=[];directory=work/'frames';directory.mkdir(exist_ok=True)
while True:
 ok,bgr=cap.read()
 if not ok:break
 path=directory/f'{len(images):04d}.png';cv2.imwrite(str(path),bgr);images.append(path)
cap.release();start=time.monotonic()
if not (work/'features.npz').exists():
 bria=BriaRMBG.from_pretrained(str(out/'models/bria'),local_files_only=True).to(device).eval();pil=[]
 with torch.inference_mode():
  for i,p in enumerate(images):
   image=mod.prepare_image(str(p),np.array([1.,1.,1.]),rmbg_net=bria);pil.append(image)
   if i%20==0:print('BRIA',i,flush=True)
 del bria;torch.mps.empty_cache();pil[0].save(work/'input_crop0.png')
 proc=AutoImageProcessor.from_pretrained(str(out/'models/dino'),use_fast=False,local_files_only=True)
 dino=Dinov2Model.from_pretrained(str(out/'models/dino'),torch_dtype=getattr(torch,args.precision),local_files_only=True).to(device).eval();features=[]
 with torch.inference_mode():
  for i in range(0,len(pil),4):
   x=proc(pil[i:i+4],return_tensors='pt').pixel_values.to(device,getattr(torch,args.precision));features.append(dino(x).last_hidden_state.float().cpu().numpy())
 features=np.concatenate(features);np.savez_compressed(work/'features.npz',image_embed=features)
 del dino;torch.mps.empty_cache()
else:features=np.load(work/'features.npz')['image_embed']
feature_seconds=time.monotonic()-start
cfg=yaml.safe_load((out/'upstream/demo/configs/demo_zoo.yaml').read_text());cfg['runtime']['device']='cpu';cfg['data']['base_dir']=str(work/'data/zoo1030');cfg['data']['retarget']['ref_seq']='Hamster#Hamster-RollAttack/y60'
b=build_inference_batch(cfg,features);J=int(b['J_valid'][0]);T=b['image_embed'].shape[1];gscale=float(b['global_scale'][0]);np.savez_compressed(work/'batch.npz',**{k:v.numpy() for k,v in b.items() if torch.is_tensor(v)})
stored=b['ref_image_embed'][0].numpy().astype('float32');feat_diff=features[0]-stored
m=instantiate_from_config(cfg['model']);cp=torch.load(out/'models/weights/video2pos2rot_epoch60.pt',map_location='cpu',weights_only=True);m.load_state_dict(cp['model'],strict=True);del cp;m=m.to(device).eval();start=time.monotonic()
with torch.inference_mode():r=m({k:v.to(device) if torch.is_tensor(v) else v for k,v in b.items()},attention_kwargs=cfg['model']['attention_kwargs'],pose_source_mode='pred')
pos=r['pred_position'][0,:,:J].cpu().numpy();r6=r['pred_rot6d'][0,:,:J].cpu().numpy();inference_seconds=time.monotonic()-start
anim,names,ft=BVH.load(str(work/'data/zoo1030/bvh/Hamster#Hamster-RollAttack/y60.bvh'))
local=rotation_6d_to_matrix(torch.tensor(r6)).numpy();gp=np.zeros((T,J,3));gr=np.zeros((T,J,3,3))
for j,p in enumerate(anim.parents):
 if p<0:gr[:,j]=local[:,j]
 else:gr[:,j]=gr[:,p]@local[:,j];gp[:,j]=gp[:,p]+np.einsum('tab,b->ta',gr[:,p],anim.offsets[j])
pose_npz=np.load(work/'data/zoo1030/bvh_pose/Hamster#Hamster-RollAttack/y60.npz');gp=gp*float(pose_npz['scale'])/gscale
gt=b['position'][0,:T,:J].numpy()
np.savez_compressed(work/'prediction.npz',position=pos,rot6d=r6,fk=gp,gt=gt,parents=anim.parents,names=np.array(names),fps=fps)
report=dict(frames=T,joints=J,fps=fps,feature_seconds=feature_seconds,inference_seconds=inference_seconds,
 first_feature_mean_abs_error=float(abs(feat_diff).mean()),first_feature_cosine=float(np.dot(features[0].ravel(),stored.ravel())/(np.linalg.norm(features[0])*np.linalg.norm(stored))),
 normalized_pose_mpjpe=float(np.linalg.norm(pos-gt,axis=-1).mean()),normalized_fk_mpjpe=float(np.linalg.norm(gp-gt,axis=-1).mean()),
 upstream_batch=True,preprocessing_change=f'CUDA placement ported to MPS; DINO {args.precision}; BRIA/crop/batch algorithms upstream',strict_checkpoint=True)
(work/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
