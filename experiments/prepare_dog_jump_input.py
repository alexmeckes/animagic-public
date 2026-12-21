"""Native-time frame selection and cached local BRIA alpha; no per-frame recentering."""
from pathlib import Path
import sys,json,hashlib,tarfile
import numpy as np,cv2,torch
import torch.nn.functional as F
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_jump';CACHE=ROOT/'experiments/out/salvage_mocapanything';sys.path.insert(0,str(CACHE/'upstream'))
from preprocess.briarmbg import BriaRMBG
cap=cv2.VideoCapture(str(OUT/'source.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);T=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));assert T/fps>=4;indices=np.rint(np.linspace(0,T-1,31)).astype(int);output_fps=30*fps/(T-1);frames=[]
for idx in indices:
 cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,bgr=cap.read();assert ok;frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
cap.release();out=OUT/'input';out.mkdir(exist_ok=False);src=OUT/'source-frames';src.mkdir(exist_ok=False);torch.set_num_threads(6);device='mps' if torch.backends.mps.is_available() else 'cpu';net=BriaRMBG.from_pretrained(str(CACHE/'models/bria'),local_files_only=True).to(device).eval();records=[]
with torch.inference_mode():
 for i,rgb in enumerate(frames):
  Image.fromarray(rgb).save(src/f'{i:04d}.png');x=torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None].to(device)/255;inp=F.interpolate(x,size=(1024,1024),mode='bilinear',align_corners=False)-.5;pred=net(inp)[0][0];pred=F.interpolate(pred,size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0];alpha=((pred-pred.min())/(pred.max()-pred.min()).clamp_min(1e-6)*255).cpu().numpy().astype('uint8');rgba=Image.fromarray(rgb).convert('RGBA');rgba.putalpha(Image.fromarray(alpha));rgba.save(out/f'{i:04d}.png');records.append(dict(frame=i,source_frame=int(indices[i]),alpha_bbox=Image.fromarray(alpha>127).getbbox(),foreground_fraction=float((alpha>127).mean())));print('MASK',i+1,'/31',flush=True)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
for chunk in range(3):
 ids=list(range(chunk*11,min(31,(chunk+1)*11)));sheet=Image.new('RGB',(1500,360*((len(ids)+2)//3)),(225,232,241))
 for j,i in enumerate(ids):
  rgba=Image.open(out/f'{i:04d}.png');bg=Image.new('RGBA',rgba.size,(205,215,228,255));im=Image.alpha_composite(bg,rgba).convert('RGB').resize((500,320));sheet.paste(im,(j%3*500,j//3*360+30));ImageDraw.Draw(sheet).text((j%3*500+5,j//3*360),f'Frame {i} | {indices[i]/fps:.3f}s',font=font,fill='black')
 sheet.save(OUT/f'input-sheet-{chunk}.jpg',quality=94)
with tarfile.open(OUT/'input.tar.gz','w:gz') as archive:archive.add(out,arcname='input')
(OUT/'input-provenance.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256((OUT/'source.mp4').read_bytes()).hexdigest(),source_fps=fps,source_frame_count=T,selected_indices=indices.tolist(),output_fps=output_fps,sample_times_seconds=(indices/fps).tolist(),frames=31,mask_model='Cached briaai/RMBG-1.4',mask_weights_sha256=hashlib.sha256((CACHE/'models/bria/model.safetensors').read_bytes()).hexdigest(),mask_device=device,crop='None; original pixels and frame dimensions retained',records=records,input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.png'))}),indent=2)+'\n')
