"""Check whether the contact-plane inequalities reject known noncrossing truth."""
import json
import numpy as np
from experiments.salvage_arm_triangle_repair import OUT
from experiments.salvage_arm_contact_control import Control
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump

c=Control();truth=vertices(c.r,dict(np.load(OUT/'truth.npz')))
rows=json.loads((OUT/'perturbed_start/0000-audit.json').read_text())['rows'];pairs=set()
for row in rows:
 if row['frame']%4:continue
 for side in row['sides']:pairs.update((row['frame']//4,a,b)for a,b in side['pairs'])
x=np.array(sorted(pairs));af=c.r.faces[x[:,1]];bf=c.r.faces[x[:,2]];a=truth[x[:,0,None],af];b=truth[x[:,0,None],bf]
n=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]);n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-12)
d=((a-b.mean(1)[:,None])*n[:,None]).sum(-1)
distal=np.isin(c.dom[af],[14,15,20,21]).sum(1)>=2
stats={}
for label,keep in [('distal',distal),('upperarm',~distal)]:
 stats[label]=dict(pair_constraints=int(keep.sum()),known_clear_truth_violates=int((d[keep].min(1)<0).sum()),minimum_signed_plane_distance=float(d[keep].min()))
order=np.argsort(d.min(1))[:10]
dump(OUT/'plane-diagnosis.json',dict(scope='Read-only oracle analysis. Evaluate initial intersecting-pair constraints at known truth with truth body facets. Not used for fitting or selection.',
 finding='Requiring all vertices outside an extended bodyfacet plane is stronger than nonintersection of the finite triangles on this curved character.',stats=stats,
 worst=[dict(frame=int(x[i,0]),arm_face=int(x[i,1]),body_face=int(x[i,2]),signed_distances=d[i].tolist())for i in order]))
print(stats)
