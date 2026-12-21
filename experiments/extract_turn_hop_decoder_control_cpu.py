"""Exploratory zero-surface readout of saved fields, without DMC domain closure."""
from pathlib import Path
import json,hashlib,sys,time
sys.path.insert(0,'/tmp/animagic-decoder-control-tools')
import numpy as np
import skimage
from skimage.measure import marching_cubes
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for pose in ['temporal','direct']:
 src=P/f'fields/dense127-{pose}.npy';field=np.load(src);t=time.time()
 v,f,_,_=marching_cubes(-field,level=0,allow_degenerate=True)
 # Match the adaptive test's existing coordinate convention, not a new alignment.
 v=v/128*2.01-1.005;out=v[:,[2,0,1]].copy();out[:,0]*=-1
 dest=P/f'meshes/uniform127-{pose}.npz';np.savez_compressed(dest,vertices=out.astype('float32'),faces=f.astype('int32'))
 rows.append(dict(pose=pose,input_sha256=sha(src),output_sha256=sha(dest),seconds=time.time()-t,faces=len(f)))
(P/'cpu-extraction.json').write_text(json.dumps(dict(status='completed',skimage=skimage.__version__,rows=rows,
 purpose='Explore the saved full uniform field without artificial domain-boundary closure. No GPU inference or field edits.',
 limitation='Posthoc technical diagnostic, not the preregistered same-DiffDMC comparison. Changes both extraction policy and meshing algorithm relative to adaptive control. All returned triangles retained; no component removal.'),indent=2)+'\n')
print(rows)
