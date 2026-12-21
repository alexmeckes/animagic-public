"""Paired decoder parity/regional measurements and native-frame review media."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import audit_hurdle_rear as rear
from experiments.audit_hurdle_front_phase import measure as front
from experiments.compare_hurdle_centering import measure as global_measure
OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics():
 rear.OUT=OUT
 arrays={n:np.load(OUT/n/'output/deformations_vertices.npy') for n in ['baseline','shape']}
 faces={n:np.load(OUT/n/'output/deformations_faces.npy') for n in arrays}
 assert np.array_equal(faces['baseline'],faces['shape']) and np.array_equal(arrays['baseline'][0],arrays['shape'][0])
 old=ROOT/'experiments/out/dog_actionmesh_hurdle_decoder/overlap/output'
 oldv=np.load(old/'deformations_vertices.npy');oldf=np.load(old/'deformations_faces.npy')
 same_topology=bool(np.array_equal(oldf,faces['baseline']) and oldv.shape==arrays['baseline'].shape)
 parity=dict(same_topology=same_topology,exact_vertices=bool(same_topology and np.array_equal(oldv,arrays['baseline'])))
 if same_topology:parity['max_vertex_component_delta']=float(abs(oldv-arrays['baseline']).max())
 delta=np.linalg.norm(arrays['shape']-arrays['baseline'],axis=-1)
 results=dict(historical_replay=parity,paired=dict(identical_anchor=True,identical_faces=True,frame_max_displacement=delta.max(1).tolist(),frame_mean_displacement=delta.mean(1).tolist()),cases={n:dict(rear=rear.measure(OUT/n),front=front(OUT/n),whole=global_measure(OUT/n)) for n in arrays})
 # Compare boundary motion as well as shape: an earlier anchor can move the seam.
 masks=dict(np.load(OUT/'baseline-regions.npz'));masks['whole_mesh']=np.ones(arrays['baseline'].shape[1],dtype=bool)
 height=float(np.ptp(arrays['baseline'][0,:,2]));temporal={}
 for name,v in arrays.items():
  step=np.linalg.norm(np.diff(v,axis=0),axis=-1)/height
  temporal[name]={region:[dict(from_frame=i,to_frame=i+1,step_p95_over_rest_height=float(np.percentile(step[i,mask],95)),step_mean_over_rest_height=float(step[i,mask].mean())) for i in range(30)] for region,mask in masks.items()}
 results['temporal']=dict(cases=temporal,scope='Per-frame vertex displacement / shared rest height, not calibrated speed or independent stutter acceptance; inspect8->9,15->16 and23->24 against source.')
 (OUT/'measurements.json').write_text(json.dumps(results,indent=2)+'\n')
 print(json.dumps(dict(parity=parity,changed_frames=np.flatnonzero(delta.max(1)>0).tolist()),indent=2))
def media():
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
 for view in ['x','minus_x','quarter']:
  folder=OUT/f'comparison-{view}-frames';folder.mkdir(exist_ok=True)
  for i in range(31):
   im=Image.new('RGB',(1500,610),'#eaf0f7');d=ImageDraw.Draw(im)
   src=Image.open(OUT/'input'/f'{i:04}.png').convert('RGBA');bg=Image.new('RGBA',src.size,'#dce3eb');bg.alpha_composite(src)
   panels=[bg.convert('RGB')]+[Image.open(OUT/n/f'render-{view}'/f'{i:04}.png') for n in ['baseline','shape']]
   for k,(p,label) in enumerate(zip(panels,['SOURCE POSE (centered)','BEFORE: recovered surface','TEST: preserve local shape'])):
    d.text((k*500+12,15),label,font=font,fill='#192d41');p=ImageOps.contain(p,(490,490));im.paste(p,(k*500+(500-p.width)//2,60+(490-p.height)//2))
   d.text((12,562),f'{i/6:.3f}s | Fixed recovery + local shape fit | Raw surfaces, no rig | Fixed shared camera | 31 poses at 6 fps',font=small,fill='#192d41');im.save(folder/f'{i:04}.png')
  subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-vf','fps=24','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison-{view}.mp4')],check=True)
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'comparison-{view}.gif')],check=True)
  for start,end in [(0,11),(11,22),(22,31)]:
   sheet=Image.new('RGB',(1500,220*(end-start)),'#eaf0f7')
   for row,i in enumerate(range(start,end)):
    # Three original panels cropped separately preserve usable aspect ratio.
    orig=Image.open(folder/f'{i:04}.png')
    for k in range(3):
     p=orig.crop((500*k,50,500*k+500,550));p=ImageOps.contain(p,(440,195));sheet.paste(p,(500*k+(500-p.width)//2,row*220+22))
    ImageDraw.Draw(sheet).text((8,row*220+2),f'Frame {i} / {i/6:.3f}s | source / before / shape fit',font=small,fill='black')
   sheet.save(OUT/f'all-poses-{view}-{start:02}.jpg',quality=94)
if __name__=='__main__':
 metrics()
 if '--metrics-only' not in sys.argv:media()
