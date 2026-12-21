"""Local truth-based diagnostics; never alter recovered vertices or fit a rig."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_rotation_control'
CASES=['articulation','rotation','combined']


def rigid(x,y):
    xc=x.mean(0);yc=y.mean(0);a=x-xc;b=y-yc
    u,s,vt=np.linalg.svd(a.T@b);sign=np.ones(3);sign[-1]=np.linalg.det(vt.T@u.T)
    R=(vt.T*sign)@u.T
    return R,yc-R@xc


def similarity(x,y):
    R,_=rigid(x,y);a=x-x.mean(0);b=y-y.mean(0)
    scale=np.sum((a@R.T)*b)/np.sum(a*a)
    return R,scale,y.mean(0)-scale*(R@x.mean(0))


def register(anchor,truth):
    # Fixed initial pose only. Same forward/up convention initializes similarity ICP.
    s=np.ptp(truth[:,2])/np.ptp(anchor[:,2]);R=np.eye(3)
    t=(truth.min(0)+truth.max(0))/2-s*(anchor.min(0)+anchor.max(0))/2
    tree=cKDTree(truth);history=[]
    for _ in range(50):
        a=anchor@(s*R).T+t
        distances,ix=tree.query(a);keep=distances<=np.percentile(distances,90)
        back,iy=cKDTree(a).query(truth);valid=back<=np.percentile(back,90)
        x=np.concatenate([anchor[keep],anchor[iy[valid]]]);y=np.concatenate([truth[ix[keep]],truth[valid]])
        R,s,t=similarity(x,y)
        history.append(float(np.mean(distances)))
    a=anchor@(s*R).T+t
    distance,ix=tree.query(a)
    return a,dict(rotation=R.tolist(),scale=float(s),translation=t.tolist(),iterations=50,opening_nearest_p95=float(np.percentile(distance,95)),history=history),ix


def edge_measures(v,faces):
    e=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    length=np.linalg.norm(v[0,e[:,0]]-v[0,e[:,1]],axis=-1);good=length>1e-6;e=e[good];length=length[good]
    ratios=np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=-1)/length
    return ratios,e,length


def main():
    gt=np.load(OUT/'truth.npz');rest=gt['rest'];H=float(np.ptp(rest[:,2]));truth_unique=np.unique(np.round(rest,7),axis=0)
    raw={n:np.load(OUT/n/'output/deformations_vertices.npy') for n in CASES}
    faces=np.load(OUT/CASES[0]/'output/deformations_faces.npy')
    for n in CASES:
        assert np.array_equal(raw[n][0],raw[CASES[0]][0])
        assert np.array_equal(faces,np.load(OUT/n/'output/deformations_faces.npy'))
    a,registration,nearest=register(raw[CASES[0]][0],truth_unique)
    R=np.array(registration['rotation']);s=registration['scale'];t=np.array(registration['translation'])
    mapped=truth_unique[nearest]
    torso=(mapped[:,2]>.23)&(mapped[:,2]<.37)&(mapped[:,1]>-.13)&(mapped[:,1]<.23)
    assert torso.sum()>30
    registration.update(torso_points=int(torso.sum()),height=H,limits='Approximate anchor geometry; one initial similarity fit only. Dynamic translations removed for surface comparison because input was silhouette-centered. No per-frame rotational/scale alignment of surface-distance scores.')
    (OUT/'initial-registration.json').write_text(json.dumps(registration,indent=2)+'\n')
    result={}
    for n in CASES:
        v=raw[n]@(s*R).T+t
        truth=np.load(OUT/n/'truth.npz');target=truth['vertices'];Q=truth['root_rotation']
        ratios,e,L=edge_measures(raw[n],faces)
        tr,_,_=edge_measures(target,truth['faces'])
        rows=[]
        for i in range(31):
            fit,shift=rigid(v[0],v[i]);res=np.linalg.norm(v[0]@fit.T+shift-v[i],axis=-1)/H
            torso_fit,_=rigid(v[0,torso],v[i,torso]);rotation_error=np.rad2deg(np.arccos(np.clip((np.trace(torso_fit@Q[i].T)-1)/2,-1,1)))
            aa=v[i]-v[i].mean(0);bb=target[i]-target[i].mean(0)
            da=cKDTree(bb).query(aa)[0]/H;db=cKDTree(aa).query(bb)[0]/H
            rows.append(dict(frame=i,seconds=i/6,known_yaw_degrees=float(np.rad2deg(gt['yaw'][i])) if n!='articulation' else 0.,recovered_rotation_magnitude_degrees=float(np.rad2deg(np.arccos(np.clip((np.trace(fit)-1)/2,-1,1)))),edge_ratio_p95=float(np.percentile(ratios[i],95)),fraction_edges_over_2x=float(np.mean(ratios[i]>2)),abs_edge_log_ratio_p95=float(np.percentile(abs(np.log(np.maximum(ratios[i],1e-12))),95)),truth_abs_edge_log_ratio_p95=float(np.percentile(abs(np.log(np.maximum(tr[i],1e-12))),95)),rigid_residual_p95_over_height=float(np.percentile(res,95)),torso_rotation_error_degrees=float(rotation_error),centered_surface_error_p95_over_height=float(np.percentile(np.concatenate([da,db]),95))))
        windows=[];ownership={};predictions={}
        for k in range(3):
            folder=OUT/n/'windows';wv=np.load(folder/f'{k:02d}_vertices.npy');times=json.loads((folder/f'{k:02d}-times.json').read_text());frame_ids=np.rint(times['output_times']).astype(int)
            assert len(wv)==len(frame_ids)
            per=[]
            for fi,p in zip(frame_ids,wv):
                rt=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=-1)/L
                owner=ownership.setdefault(int(fi),k)
                if owner==k:assert np.array_equal(p,raw[n][fi]),(n,k,fi)
                predictions.setdefault(int(fi),[]).append((k,p))
                per.append(dict(frame=int(fi),retained=owner==k,edge_ratio_p95=float(np.percentile(rt,95)),fraction_edges_over_2x=float(np.mean(rt>2))))
            windows.append(dict(index=k,input_times=times['input_times'],frames=per))
        differences=[]
        for fi,ps in predictions.items():
            for (ka,pa),(kb,pb) in zip(ps,ps[1:]):
                differences.append(dict(frame=fi,window_a=ka,window_b=kb,vertex_difference_p95_over_height=float(np.percentile(np.linalg.norm(pa-pb,axis=-1)*s/H,95))))
        result[n]=dict(per_frame=rows,windows=windows,overlap_differences=differences,summary=dict(max_edge_ratio_p95=max(x['edge_ratio_p95'] for x in rows),max_fraction_edges_over_2x=max(x['fraction_edges_over_2x'] for x in rows),max_rigid_residual_p95_over_height=max(x['rigid_residual_p95_over_height'] for x in rows),ending=rows[-1]),first_write_assembly_exact=True)
        np.savez_compressed(OUT/n/'aligned-recovery.npz',vertices=v,faces=faces)
    # Verify evaluator conventions with a rigidly transformed exact mesh.
    angle=.83;qc=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    move=np.array([.3,-.2,.1]);fit,shift=rigid(rest,rest@qc.T+move)
    assert np.max(abs(fit-qc))<1e-10 and np.max(abs(shift-move))<1e-10
    # Oracle only: uses the known turn and a separately rendered no-turn input.
    # It demonstrates a possible decomposition, not a solution from the combined video.
    no_turn=np.load(OUT/'articulation/aligned-recovery.npz')['vertices']
    combined_truth=np.load(OUT/'combined/truth.npz');pivot=combined_truth['pivot'];Q=combined_truth['root_rotation']
    oracle=np.einsum('fij,fvj->fvi',Q,no_turn-pivot)+pivot
    folder=OUT/'factorized-oracle';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'aligned-recovery.npz',vertices=oracle,faces=faces)
    oracle_rows=[]
    for i in range(31):
        aa=oracle[i]-oracle[i].mean(0);bb=combined_truth['vertices'][i]-combined_truth['vertices'][i].mean(0)
        d=np.concatenate([cKDTree(bb).query(aa)[0],cKDTree(aa).query(bb)[0]])/H
        oracle_rows.append(dict(frame=i,seconds=i/6,centered_surface_error_p95_over_height=float(np.percentile(d,95))))
    oracle_report=dict(status='oracle_diagnostic_only',requires=['Exact known yaw','Separate no-turn rendered video'],no_extra_gpu_inference=True,per_frame=oracle_rows,shape_strain='Exactly inherited from articulation-only recovery; rigid composition cannot repair its existing shape errors.')
    (folder/'report.json').write_text(json.dumps(oracle_report,indent=2)+'\n')
    summary=dict(cases=result,oracle=oracle_report,registration=registration,rigid_evaluator_control='passed known rotation+translation',threshold_policy='Descriptive measurements plus visual review; no universal numeric qualification threshold',hashes={n:hashlib.sha256((OUT/n/'output/deformations_vertices.npy').read_bytes()).hexdigest() for n in CASES})
    (OUT/'measurements.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({n:result[n]['summary'] for n in CASES},indent=2))


if __name__=='__main__':main()
