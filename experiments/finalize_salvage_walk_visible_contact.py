"""Visibility control, common-coverage comparison and hash-bound failure review."""
from pathlib import Path
import sys,json,ctypes
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup
from experiments.salvage_walk_visibility import HandRaster
from experiments.salvage_walk_visible_contact import OUT,BASE
from experiments.salvage_goofy_fall import sha,dump

def main():
 r,cam,_,_=setup();rr=HandRaster(r,cam)
 verts=np.ascontiguousarray([[10.,10.,1.],[60.,10.,1.],[10.,60.,1.],[10.,10.,2.],[60.,10.,2.],[10.,60.,2.]])
 def draw(f,labels):
  f=np.ascontiguousarray(f,np.int32);labels=np.ascontiguousarray(labels,np.int32);im=np.zeros((80,80),np.uint8);rr.call(verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),2,80,80,im.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)));return im
 a=draw([[0,1,2],[3,4,5]],[0,1]);b=draw([[3,4,5],[0,1,2]],[1,0]);c=draw([[0,1,2],[3,4,5]],[1,0]);assert not a.any()and np.array_equal(a,b)and(c==1).sum()>1000
 dump(OUT/'raster-control.json',dict(body_occludes_hand=True,draw_order_invariant=True,front_hand_pixels=int((c==1).sum()),scope='Exact synthetic depth occlusion, not source semantics or full3Drecovery.'))
 z=json.loads((OUT/'metrics.json').read_text());common={}
 for side in[0,1]:
  bb={(o['frame'],o['side']):o for o in z['baseline']['rows']if o['side']==side and o['split']=='heldout'};cc={(o['frame'],o['side']):o for o in z['candidate']['rows']if o['side']==side and o['split']=='heldout'};keys=[k for k in bb if bb[k]['visible_error']is not None and cc[k]['visible_error']is not None];common[str(side)]=dict(count=len(keys),baseline_visible_mean=float(np.mean([bb[k]['visible_error']for k in keys])),candidate_visible_mean=float(np.mean([cc[k]['visible_error']for k in keys])))
 dump(OUT/'common-visibility.json',common)
 for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/p)==h,p
 assert sha(OUT/'baseline.npz')==sha(BASE/'candidate.npz');media={}
 for p in OUT.glob('*.mp4'):
  cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   n+=1
  cap.release();assert n==64 and abs(fps-(6.4 if '-slow' in p.stem else 12.8))<1e-6;media[p.name]=dict(frames=n,fps=fps,sha256=sha(p))
 assert len(media)==4;dump(OUT/'media-validation.json',media)
 dump(OUT/'summary.json',dict(technical_status='evaluated',status='rejected',export=False,reviewer='Codex agent',user_acceptance=False,reason='Fewer crossings and full near-hand visibility, but source placement regresses and crossings remain. Visible preview includes exaggerated backward arm swing.',review='docs/reviews/salvage-walk-visible-contact.md'))
 files=[p for p in OUT.iterdir()if p.is_file()and p.name!='review-hashes.json']+[Path(__file__),ROOT/'docs/reviews/salvage-walk-visible-contact.md']
 files += [ROOT/'experiments'/x for x in ['salvage_walk_visible_contact.py','salvage_walk_visibility.py','render_salvage_walk_visible_contact.py','review_salvage_walk_visible_contact.py','audit_salvage_walk_visible_contact.py','check_salvage_walk_visible_triangles.py','salvage_walk_posture_fit.py','salvage_landmark_fall.py']]
 dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in files});print(json.dumps(common,indent=2))
if __name__=='__main__':main()
