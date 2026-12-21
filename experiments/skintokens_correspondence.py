"""Verify prediction/export correspondence through unique geometric triangles.

Export may split vertices for normals/UVs. A nearest-position match alone cannot
choose between seam copies with different postprocessed weights.
"""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def correspondence(raw, rig):
    columns=[int(n.removeprefix('bone_')) for n in rig.bone_names]
    a=raw['joints'][columns];b=rig.arm_to_world(rig.heads);ac=a-a.mean(0);bc=b-b.mean(0)
    u,_,vt=np.linalg.svd(ac.T@bc);q=vt.T@u.T;s=float(np.sum((ac@q.T)*bc)/np.sum(ac**2))
    aligned=(raw['vertices']-a.mean(0))@q.T*s+b.mean(0)
    unique,first,inverse=np.unique(raw['vertices'],axis=0,return_index=True,return_inverse=True)
    distances,positions=cKDTree(aligned[first]).query(rig.verts_world)
    if distances.max()>rig.diag*1e-6:raise ValueError('Export geometry does not align with prediction')
    signatures=defaultdict(list)
    for i,f in enumerate(raw['faces']):signatures[tuple(sorted(inverse[f]))].append(i)
    if any(len(x)!=1 for x in signatures.values()):raise ValueError('Ambiguous overlapping source triangles')
    mapping=np.full(len(rig.verts_world),-1,int);seen=[]
    for face in rig.faces:
        key=tuple(sorted(positions[face]));candidates=signatures.get(key,[])
        if len(candidates)!=1:raise ValueError('No unique source triangle for exported face')
        source_face=raw['faces'][candidates[0]];seen.append(candidates[0])
        for v in face:
            corners=source_face[inverse[source_face]==positions[v]]
            if len(corners)!=1:raise ValueError('Ambiguous triangle corner')
            j=int(corners[0])
            if mapping[v]!=-1 and mapping[v]!=j:raise ValueError('Exporter merged distinct source seam rows')
            mapping[v]=j
    if sorted(seen)!=list(range(len(raw['faces']))) or np.any(mapping<0):raise ValueError('Missing triangle/vertex coverage')
    return aligned,mapping,columns,{'max_position_error':float(distances.max()),'source_vertices':len(aligned),'export_vertices':len(mapping),
        'source_rows_covered':int(len(np.unique(mapping))),'triangle_bijection':True,'method':'Joint-derived similarity; unique geometric triangle and corner identity, with consistency across incident faces.'}
