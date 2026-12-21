"""Compare a frozen overlap baseline and soft latent guidance."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R = Path(__file__).resolve().parents[1]
P = R/'experiments/out/dog_turn_hop_soft_latent'
B = R/'experiments/out/dog_turn_hop_stage1_overlap'


def describe(v,f):
    used, inv = np.unique(f,return_inverse=True)
    v,f = v[used], inv.reshape(f.shape)
    tri = v[f].astype(float)
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    e = np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    graph = coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v))).tocsr()
    count, labels = connected_components(graph,directed=False)
    weights = np.bincount(labels[f[:,0]],weights=area,minlength=count)
    weights = np.sort(weights[weights>0])[::-1]
    rng = np.random.default_rng(442)
    ids = rng.choice(len(f),size=20000,p=area/area.sum())
    uv = rng.random((20000,2))
    mask = uv.sum(1)>1
    uv[mask] = 1-uv[mask]
    pts = tri[ids,0]+uv[:,:1]*(tri[ids,1]-tri[ids,0])+uv[:,1:]*(tri[ids,2]-tri[ids,0])
    return dict(surface_vertices=len(v),faces=len(f),nonzero_area_components=len(weights),
        largest_component_area_fraction=float(weights[0]/weights.sum()),surface_area=float(area.sum())), pts


def main():
    arrays = {n:np.load(P/n/'deformations_vertices.npy') for n in ['baseline','candidate']}
    f = np.load(P/'baseline/deformations_faces.npy')
    assert np.array_equal(f,np.load(P/'candidate/deformations_faces.npy'))
    rest = arrays['baseline'][0]
    H = float(np.ptp(rest[:,2]))
    edges = np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    lengths = np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
    valid = lengths>1e-6
    area0 = np.linalg.norm(np.cross(rest[f[:,1]]-rest[f[:,0]],rest[f[:,2]]-rest[f[:,0]]),axis=1)/2
    valid_area = area0>1e-10
    result = dict(height=H,methods={},comparison={},limits=[
        'Independent changing-topology surfaces have no cross-frame vertex identities.',
        'Component counts and surface discrepancy do not establish anatomy or pose fidelity.',
        'Fixed original mesh edges give stretch diagnostics, not ground-truth deformation.',
        'No calibrated source camera, ground truth, contacts, skeleton or game export evaluated.', 'Frame17 has a soft shape target. Frames16/18/19 have geometry priors;20-30 have unchanged latents. No frame has observed 3D truth.'])
    for name,v in arrays.items():
        independent_root = B/'independent' if name=='baseline' else P/'independent'
        rows=[]
        for i in range(31):
            y=v[i]
            ratio=np.linalg.norm(y[edges[:,0]]-y[edges[:,1]],axis=1)[valid]/lengths[valid]
            areas=np.linalg.norm(np.cross(y[f[:,1]]-y[f[:,0]],y[f[:,2]]-y[f[:,0]]),axis=1)/2
            a=np.load(independent_root/f'{i:04d}.npz')
            ir,ip=describe(a['vertices'],a['faces'])
            _,tp=describe(y,f)
            distances=[cKDTree(tp).query(ip,workers=4)[0]/H,cKDTree(ip).query(tp,workers=4)[0]/H]
            rows.append(dict(frame=i,seconds=i/6,edge_log_strain_p95=float(np.percentile(abs(np.log(np.maximum(ratio,1e-10))),95)),
                fraction_edges_over2=float((ratio>2).mean()),fraction_edges_over3=float((ratio>3).mean()),
                fraction_edges_below_half=float((ratio<.5).mean()),
                fraction_triangles_below_tenth=float((areas[valid_area]/area0[valid_area]<.1).mean()),
                independent=ir,tracked_vs_independent_p95_over_height=max(float(np.percentile(d,95)) for d in distances)))
        result['methods'][name]=dict(rows=rows,
            held_end_vertex_step_p95_over_height=np.percentile(np.linalg.norm(np.diff(v[24:],axis=0),axis=-1)/H,95,axis=1).tolist(),
            worst_edge_log_strain_p95=max(row['edge_log_strain_p95'] for row in rows))
    for method in result['methods'].values():
        rows = [r for r in method['rows'] if r['frame']>=16 and r['frame']!=17]
        method['unsupplied_changed_frames'] = dict(
            frames=[r['frame'] for r in rows],
            worst_edge_log_strain_p95=max(r['edge_log_strain_p95'] for r in rows),
            mean_fraction_edges_over2=float(np.mean([r['fraction_edges_over2'] for r in rows])),
            mean_fraction_triangles_below_tenth=float(np.mean([r['fraction_triangles_below_tenth'] for r in rows])))
    delta=np.linalg.norm(arrays['candidate']-arrays['baseline'],axis=-1)/H
    result['comparison']['per_frame_vertex_delta_p95_over_height']=np.percentile(delta,95,axis=1).tolist()
    result['comparison']['early_mesh_max_coordinate_error']=float(abs(arrays['candidate'][:16]-arrays['baseline'][:16]).max())
    for name,method in result['methods'].items():
        for label,indices in [('jump_neighbors',[16,18,19]),('unchanged_latent_holdout',list(range(20,31)))]:
            selected=[method['rows'][i] for i in indices]
            method[label]=dict(frames=indices,mean_fraction_edges_over2=float(np.mean([r['fraction_edges_over2'] for r in selected])),
                mean_fraction_triangles_below_tenth=float(np.mean([r['fraction_triangles_below_tenth'] for r in selected])))
    clean=np.load(P/'aligned17.npz');_,clean_points=describe(clean['vertices'],clean['faces'])
    result['comparison']['frame17_clean_surface_fit']={}
    for name,vertices in arrays.items():
        _,points=describe(vertices[17],f)
        distances=np.concatenate([cKDTree(points).query(clean_points,workers=4)[0],cKDTree(clean_points).query(points,workers=4)[0]])/H
        result['comparison']['frame17_clean_surface_fit'][name]=dict(p95_over_height=float(np.percentile(distances,95)),rms_over_height=float(np.sqrt(np.mean(distances**2))))
    (P/'measurements.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({n:dict(worst=x['worst_edge_log_strain_p95'],frame17=x['rows'][17],final=x['rows'][-1]) for n,x in result['methods'].items()},indent=2))


if __name__=='__main__':
    main()
