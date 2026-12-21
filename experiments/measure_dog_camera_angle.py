"""Evaluate each recovery against shared local truth, without pose repair."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from measure_dog_rotation_control import rigid, similarity, edge_measures
from turn_hop_pose_anchor_geometry import samples

R=Path(__file__).resolve().parents[1]
P=R/'experiments/out/dog_camera_angle'


def angle(rotation):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1))))


def register(anchor, rest, initial_rotation):
    rotation=initial_rotation.copy()
    scale=np.ptp(rest[:,2])/np.ptp((anchor@rotation.T)[:,2])
    shift=rest.mean(0)-scale*anchor.mean(0)@rotation.T
    tree=cKDTree(rest)
    for _ in range(50):
        transformed=anchor@(scale*rotation).T+shift
        d,ix=tree.query(transformed,workers=4)
        back,iy=cKDTree(transformed).query(rest,workers=4)
        keep=d<=np.percentile(d,90); valid=back<=np.percentile(back,90)
        x=np.concatenate([anchor[keep],anchor[iy[valid]]])
        y=np.concatenate([rest[ix[keep]],rest[valid]])
        rotation,scale,shift=similarity(x,y)
    return rotation,scale,shift


def main():
    diagnostic='--opening-axis-diagnostic' in sys.argv
    suffix='-opening-axis-diagnostic' if diagnostic else ''
    truth=np.load(P/'truth.npz');rest=truth['rest'];target=truth['vertices'];faces=truth['faces']
    height=float(np.ptp(rest[:,2]));cameras=json.loads((P/'cameras.json').read_text())
    canonical=np.asarray(cameras['side']['matrix_world'])[:3,:3]
    truth_ratio,_,_=edge_measures(target,faces)
    truth_torso=(rest[:,2]>.23)&(rest[:,2] < .37)&(rest[:,1]>-.13)&(rest[:,1]<.23)
    assert truth_torso.sum()>30
    report=dict(height=height,cases={},limits=[
        'Independent view-specific anchors have different shape/topology; percentages use each own opening edges.',
        'Initial similarity only; no later rotation or scale correction. Surface-set score removes translation only.',
        'Torso region and correspondence are approximate from opening geometry; angular errors include that uncertainty.',
        'Known input retains existing skeletal deformation and is not physical/contact ground truth.',
        'Camera azimuth/elevation and resulting image-driven anchor change together; no separation of those effects.'])
    report['posthoc_opening_axis_diagnostic']=diagnostic
    if diagnostic:
        report['diagnostic_reason']='Raw opening review shows the quarter model nose along-X and truth nose along-Y. Test one+90degree upright yaw initialization; preserve the preregistered camera-initialized failure separately. No motion-frame alignment or inference change. Absolute pose scores are exploratory.'
    rest_points=samples(rest,faces)
    for name in ['side','quarter']:
        raw=np.load(P/name/'output/deformations_vertices.npy');rf=np.load(P/name/'output/deformations_faces.npy')
        assert len(raw)==31 and np.isfinite(raw).all()
        initial=np.asarray(cameras[name]['matrix_world'])[:3,:3]@canonical.T
        if diagnostic and name=='quarter':
            initial=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        rotation,scale,shift=register(samples(raw[0],rf),rest_points,initial)
        v=raw@(scale*rotation).T+shift
        a=samples(v[0],rf);b=rest_points
        opening=max(float(np.percentile(cKDTree(b).query(a,workers=4)[0],95)),float(np.percentile(cKDTree(a).query(b,workers=4)[0],95)))/height
        pose_valid=opening<=.1
        registration=dict(rotation=rotation.tolist(),scale=float(scale),translation=shift.tolist(),
            initial_rotation=initial.tolist(),opening_symmetric_sampled_p95_over_height=opening,
            pose_comparison_valid=pose_valid,threshold=.1,fit='50steps bidirectional90%trimmed similarity on opening only, no multistart or later correction')
        _,nearest=cKDTree(rest).query(v[0],workers=4)
        torso=truth_torso[nearest];assert torso.sum()>30
        ratio,edges,lengths=edge_measures(raw,rf)
        cross=lambda q:np.linalg.norm(np.cross(q[rf[:,1]]-q[rf[:,0]],q[rf[:,2]]-q[rf[:,0]]),axis=1)/2
        area0=cross(raw[0]);valid=area0>1e-10
        rows=[]
        local_truth=[];local_recovery=[]
        for i in range(31):
            recovered_r,recovered_t=rigid(v[0,torso],v[i,torso]);expected_r,expected_t=rigid(rest[truth_torso],target[i,truth_torso])
            local_truth.append((target[i]-expected_t)@expected_r)
            local_recovery.append((v[i]-recovered_t)@recovered_r)
            pa,pb=samples(v[i],rf),samples(target[i],faces)
            pa-=v[i].mean(0);pb-=target[i].mean(0)
            d=np.concatenate([cKDTree(pb).query(pa,workers=4)[0],cKDTree(pa).query(pb,workers=4)[0]])/height
            rows.append(dict(frame=i,seconds=i/6,edge_log_strain_p95=float(np.percentile(abs(np.log(np.maximum(ratio[i],1e-12))),95)),
                fraction_edges_over2=float((ratio[i]>2).mean()),fraction_triangles_below_tenth=float((cross(raw[i])[valid]/area0[valid]<.1).mean()),
                truth_edge_log_strain_p95=float(np.percentile(abs(np.log(np.maximum(truth_ratio[i],1e-12))),95)),
                centered_surface_p95_over_height=float(np.percentile(d,95)) if pose_valid else None,
                recovered_torso_rotation_degrees=angle(recovered_r) if pose_valid else None,
                expected_torso_rotation_degrees=angle(expected_r),
                torso_rotation_error_degrees=angle(recovered_r@expected_r.T) if pose_valid else None))
        local_truth=np.asarray(local_truth);local_recovery=np.asarray(local_recovery)
        paws={}
        for side,sign in [('left',1),('right',-1)]:
            for limb,ysign in [('front',-1),('hind',1)]:
                mask=(rest[:,0]*sign>.025)&(rest[:,1]*ysign>.06)&(rest[:,2]<.035)
                inferred=mask[nearest]
                coverage=bool(mask.sum()>10 and inferred.sum()>10 and pose_valid)
                row=dict(truth_vertices=int(mask.sum()),recovered_vertices=int(inferred.sum()),comparison_valid=coverage)
                if coverage:
                    td=local_truth[:,mask].mean(1)-local_truth[0,mask].mean(0)
                    rd=local_recovery[:,inferred].mean(1)-local_recovery[0,inferred].mean(0)
                    error=np.linalg.norm(rd-td,axis=1)/height
                    peak=int(np.argmax(np.linalg.norm(td,axis=1)))
                    row.update(per_frame_displacement_error_over_height=error.tolist(),
                        rms_displacement_error_over_height=float(np.sqrt(np.mean(error**2))),
                        truth_peak_frame=peak,error_at_truth_peak_over_height=float(error[peak]))
                paws[limb+'_'+side]=row
        # Verify first-write window ownership against the saved native outputs.
        opening=np.load(P/name/'windows/00-anchor_vertices.npy')
        assert opening.shape[0]==1 and np.array_equal(opening[0],raw[0])
        owned={0:-1};window_controls=[]  # Frame0 comes directly from the opening anchor.
        for k in range(3):
            times=json.loads((P/name/f'windows/{k:02d}-times.json').read_text())['output_times']
            wv=np.load(P/name/f'windows/{k:02d}_vertices.npy')
            ids=np.rint(times).astype(int)
            assert len(ids)==len(wv)
            for index,points in zip(ids,wv):
                if index not in owned:
                    assert np.array_equal(points,raw[index]);owned[int(index)]=k
            window_controls.append(dict(window=k,frames=ids.tolist()))
        assert sorted(owned)==list(range(31))
        np.savez_compressed(P/name/f'aligned-recovery{suffix}.npz',vertices=v,faces=rf)
        (P/name/f'initial-registration{suffix}.json').write_text(json.dumps(registration,indent=2)+'\n')
        report['cases'][name]=dict(registration=registration,rows=rows,paws=paws,
            paw_metric='Approximate opening surface labels; subtract each opening patch center and remove independently fitted torso motion from truth and recovery. Local articulation only; heading scored separately.',
            first_write_assembly_exact=True,windows=window_controls,
            summary=dict(mean_surface_p95_over_height=float(np.mean([x['centered_surface_p95_over_height'] for x in rows])) if pose_valid else None,
                mean_fraction_edges_over2=float(np.mean([x['fraction_edges_over2'] for x in rows])),
                max_fraction_edges_over2=max(x['fraction_edges_over2'] for x in rows),
                worst_edge_log_strain_p95=max(x['edge_log_strain_p95'] for x in rows),ending=rows[-1]))
    q=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    recovered,shift=rigid(rest,rest@q.T+np.array([.2,-.1,.3]))
    assert np.max(abs(recovered-q))<1e-10
    assert np.max(abs(shift-np.array([.2,-.1,.3])))<1e-10
    report['evaluator_rigid_control']='passed'
    (P/f'measurements{suffix}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v['summary'] for k,v in report['cases'].items()},indent=2))


if __name__=='__main__':
    main()
