"""Measure export pruning and pose-surface parity on the reimported static rig."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from experiments.salvage_goofy_fall import dump
from experiments.salvage_walk_shoulder_fit import OUT

def main():
 expected=load_rig(OUT/'rig_data.npz');actual=load_rig(OUT/'reimported-rig.npz');distance,idx=cKDTree(expected.verts_arm).query(actual.verts_arm);order=[actual.bone_names.index(x)for x in expected.bone_names];weights=actual.weights[:,order];heads=actual.heads[order];parent=np.arange(len(expected.verts_arm))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,j in cKDTree(expected.verts_arm).query_pairs(1e-6):parent[find(i)]=find(j)
 groups=np.array([find(i)for i in range(len(parent))]);a=Counter(tuple(sorted(x))for x in groups[idx[actual.faces]]);b=Counter(tuple(sorted(x))for x in groups[expected.faces]);assert a==b
 z=np.load(OUT/'candidate.npz');G,P=z['R'],z['position'];skin=lambda v,h,w:np.einsum('tjab,njb->tna',G,w[:,:,None]*(v[:,None]-h[None]))+np.einsum('nj,tja->tna',w,P)
 ev=skin(expected.verts_arm,expected.heads,expected.weights);av=skin(actual.verts_arm,heads,weights);err=np.linalg.norm(av-ev[:,idx],axis=-1);diag=np.linalg.norm(np.ptp(expected.verts_arm,axis=0));threshold=.0001*diag
 report=dict(vertex_count_before=len(expected.verts_arm),vertex_count_after=len(actual.verts_arm),triangle_count=len(actual.faces),triangle_corner_geometry_equal_within_1e_6=True,rest_position_max_error=float(distance.max()),weights_max_error=float(abs(weights-expected.weights[idx]).max()),heads_max_error=float(abs(heads-expected.heads).max()),posed_surface_max_error=float(err.max()),posed_surface_rms=float(np.sqrt(np.mean(err**2))),posed_surface_max_percent_diagonal=float(err.max()/diag*100),surface_tolerance_percent_diagonal=.01,maximum_influences=int(np.count_nonzero(weights>0,axis=1).max()),scope='Reimported static rig evaluated on 64 frozen walk poses. Export drops tiny weights and renormalizes; no exact-weight identity claim. Not an animation or engine roundtrip.')
 assert distance.max()<1e-6 and err.max()<threshold and report['maximum_influences']<=4;dump(OUT/'roundtrip.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
