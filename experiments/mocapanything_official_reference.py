import sys,json,time
from pathlib import Path
import numpy as np,torch,yaml
out=Path(__file__).resolve().parents[1]/'experiments/out/salvage_mocapanything';sys.path.insert(0,str(out/'upstream'))
from inference.video2pose2rot import build_inference_batch
from utils.config_utils import instantiate_from_config
cfg=yaml.safe_load((out/'upstream/demo/configs/demo_zoo.yaml').read_text());cfg['runtime']['device']='cpu'
cfg['data']['base_dir']=str(out/'official/data/zoo1030');cfg['data']['retarget']['ref_seq']='Hamster#Hamster-RollAttack/y60'
f=np.load(out/'official/data/zoo1030/npz_train_image_only/Hamster#Hamster-RollAttack/y60.npz')['image_embed']
b=build_inference_batch(cfg,np.repeat(f,16,axis=0));b['position']=b['ref_position'][:,None].repeat(1,16,1,1);b['rot6d_a']=b['ref_rot6d_a'][:,None].repeat(1,16,1,1)
np.savez_compressed(out/'official/reference_batch.npz',**{k:v.numpy() for k,v in b.items() if torch.is_tensor(v)})
torch.set_num_threads(6);torch.manual_seed(42)
m=instantiate_from_config(cfg['model']);cp=torch.load(out/'models/weights/video2pos2rot_epoch60.pt',map_location='cpu',weights_only=True);m.load_state_dict(cp['model'],strict=True);del cp;m.eval()
report={}
for device in ['mps','cpu']:
 m=m.to(device);batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in b.items()};st=time.monotonic()
 with torch.inference_mode():r=m(batch,attention_kwargs=cfg['model']['attention_kwargs'],pose_source_mode='pred')
 p=r['pred_position'].cpu().numpy();r6=r['pred_rot6d'].cpu().numpy();J=int(b['J_valid'][0]);gt=b['ref_position'].numpy()
 np.savez_compressed(out/f'official/reference_{device}.npz',position=p,rot6d=r6)
 report[device]=dict(seconds=time.monotonic()-st,joints=J,mean_normalized_position_error=float(np.linalg.norm(p[:,:,:J]-gt[:,None,:J],axis=-1).mean()),pred_extent=float(np.ptp(p[:,:,:J],axis=2).max()),ref_extent=float(np.ptp(gt[:,:J],axis=1).max()))
 print(device,report[device],flush=True)
a=np.load(out/'official/reference_mps.npz');c=np.load(out/'official/reference_cpu.npz');report['parity']={k:float(np.abs(a[k]-c[k]).max()) for k in a.files}
(out/'official/reference_probe.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
