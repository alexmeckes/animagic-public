"""Frozen-control evaluation; never use these truth metrics for fitting/selection."""
from pathlib import Path
import json,shutil
import numpy as np
import experiments.salvage_arm_contact_control as c
from experiments.salvage_arm_triangle_repair import OUT,BASE
from experiments.salvage_goofy_fall import dump

variants=['truth','initial','old_correct','old_perturbed','correct_start']
for name,old in [('old_correct','truth_start_full'),('old_perturbed','perturbed_full')]:
 shutil.copy2(BASE/(old+'.npz'),OUT/(name+'.npz'))
selection=json.loads((OUT/'perturbed_start/fit.json').read_text())['selected']
if selection:
 variants.append('perturbed_start')
else:
 variants.append('perturbed_rejected')
 raw=np.load(OUT/'perturbed_start/0500-key.npz')['raw'];old=c.OUT;c.OUT=OUT
 try:c.Control().save('perturbed_rejected',raw)
 finally:c.OUT=old
c.OUT=OUT;c.VARIANTS=variants;c.evaluate();c.dense(variants)
r,_,_,_=c.setup();dom=r.weights.argmax(1);z=np.load(OUT/'dense-motion.npz')
truth=c.vertices(r,dict(R=z['truth_R'],position=z['truth_P']));checks={}
for name in variants:
 G,P=z[name+'_R'],z[name+'_P'];V=c.vertices(r,dict(R=G,position=P))
 protected=dict(head=float(abs(V[:,dom==17]-truth[:,dom==17]).max()),boots=float(abs(V[:,np.isin(dom,[3,4,7,8])]-truth[:,np.isin(dom,[3,4,7,8])]).max()))
 assert max(protected.values())==0
 err=max(float(abs(np.linalg.norm(P[:,j]-P[:,p],axis=-1)-np.linalg.norm(r.heads[j]-r.heads[p])).max())for j,p in enumerate(r.parents)if p>=0)
 assert err<1e-10
 edges=np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0);length=np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1);keep=length>1e-5;edges,length=edges[keep],length[keep]
 strain=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/length
 checks[name]=dict(samples=253,protected_surface_error=protected,bone_length_max_error=err,edge_ratio_min=float(strain.min()),edge_ratio_max=float(strain.max()),edge_ratio_p99=float(np.percentile(strain,99)))
assert np.max(abs(z['correct_start_R']-z['truth_R']))<1e-12
assert np.max(abs(z['correct_start_P']-z['truth_P']))<1e-12
dump(OUT/'subframe-validation.json',checks);dump(OUT/'evaluation-variants.json',variants)
