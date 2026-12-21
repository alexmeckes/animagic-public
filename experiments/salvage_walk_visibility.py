"""Actual full-scene hand visibility using the existing depth rasterizer."""
from pathlib import Path
import sys,json,ctypes
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import setup,vertices
from experiments.salvage_goofy_fall import dump
OUT=ROOT/'experiments/out/salvage_walk_visibility'
class HandRaster:
 def __init__(self,r,cam):
  self.r=r;self.cam=cam;dom=r.weights.argmax(1);self.faces=np.ascontiguousarray(r.faces,dtype=np.int32);self.labels=np.zeros(len(r.faces),np.int32)
  for s,j in enumerate([15,21]):self.labels[(dom[r.faces]==j).sum(1)>=2]=s+1
  lib=ctypes.CDLL(str(ROOT/'experiments/out/salvage_head_structure/raster.dylib'));self.call=lib.raster;self.call.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_ubyte)]
 def render(self,v):
  c=v@self.cam.R_wc.T+self.cam.t_wc;depth=-c[:,2];uv=np.ascontiguousarray(np.stack([(self.cam.cx+self.cam.f_px*c[:,0]/depth)/2,(self.cam.cy-self.cam.f_px*c[:,1]/depth)/2,depth],1));out=np.zeros((360,640),np.uint8);self.call(uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),self.faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),self.labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),len(self.faces),640,360,out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)));return out
 def centers(self,V):
  centers=np.full((len(V),2,2),np.nan);areas=np.zeros((len(V),2),int)
  for t,v in enumerate(V):
   mask=self.render(v)
   for s in range(2):
    y,x=np.where(mask==s+1);areas[t,s]=len(x)
    if len(x):centers[t,s]=[2*(x.mean()+.5),2*(y.mean()+.5)]
  return centers,areas
if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True);r,cam,_,_=setup();z=dict(np.load(ROOT/'experiments/out/salvage_walk_reattach_arms/candidate.npz'));V=vertices(r,z);cent,area=HandRaster(r,cam).centers(V);dom=r.weights.argmax(1);full=np.stack([cam.project(V[:,dom==j].mean(1))for j in[15,21]],1);obs=json.loads((ROOT/'experiments/out/salvage_walk_arm_clearance/observations.json').read_text());rows=[]
 for o in obs:
  t,s=o['frame'],o['side'];rows.append(dict(**o,visible_pixels=int(area[t,s]),full_error=float(np.linalg.norm(full[t,s]-o['uv'])),visible_error=float(np.linalg.norm(cent[t,s]-o['uv']))if area[t,s] else None,centroid_shift=float(np.linalg.norm(cent[t,s]-full[t,s]))if area[t,s]else None))
 dump(OUT/'baseline.json',rows)
 for s in[0,1]:
  ee=[x for x in rows if x['side']==s];print(s,'visible',sum(x['visible_pixels']>0 for x in ee),'of',len(ee),'full err',np.mean([x['full_error']for x in ee]),'visible err',np.mean([x['visible_error']for x in ee if x['visible_error']is not None]),'shift',np.mean([x['centroid_shift']for x in ee if x['centroid_shift']is not None]))
