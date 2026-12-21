"""Controlled dense/top-four weight comparison on one saved deckhand prediction.

The semantic map is declared after inspecting joint positions, then frozen for all
variants. It changes labels in the retarget adapter only, never joint geometry.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from animagic.rig import load_rig
from animagic.reference_motion import retarget, CyclicExemplar
from animagic.character_profile import probe_poses
from animagic.stages.contact_cleanup import fk
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import pose_sheet
from animagic.stages.fit import build_bvh
from animagic.stages.motion_quality import sha256
from animagic import bvh
from experiments.evaluate_skintokens_seams import top_four, patch_skin, compare_surface, coincidence
from experiments.skintokens_seams import seam_surface
from experiments.skintokens_correspondence import correspondence

OUT=Path('experiments/out/salvage_skintokens')
SOURCE=Path('experiments/out/salvage_run_control/reference/source_motion.npz')


def dump(p,data):
    Path(p).write_text(json.dumps(data,indent=2)+'\n')


def strain_metrics(rig, vertices, regions):
    edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
    length=np.linalg.norm(rig.verts_world[edges[:,0]]-rig.verts_world[edges[:,1]],axis=1)
    good=length>rig.diag*1e-6;edges=edges[good];length=length[good]
    strain=abs(np.linalg.norm(vertices[:,edges[:,0]]-vertices[:,edges[:,1]],axis=-1)/length-1)*100
    result={}
    for name,mask in regions.items():
        selected=mask[edges].all(1)
        if not selected.any():
            result[name]={'status':'no_coverage'};continue
        s=strain[:,selected];flat=np.unravel_index(s.argmax(),s.shape);edge=edges[selected][flat[1]]
        result[name]={'edges':int(selected.sum()),'peak_pct':float(s.max()),'p95_edge_peak_pct':float(np.percentile(s.max(0),95)),
                      'worst_frame':int(flat[0]),'worst_edge':edge.tolist(),'worst_rest_midpoint':rig.verts_world[edge].mean(0).tolist()}
    return result


def main():
    exported_reference=load_rig(OUT/'raw_transfer/rig_data.npz')
    raw=dict(np.load(OUT/'prediction_raw.npz'));post=dict(np.load(OUT/'prediction_post.npz'))
    raw_sums=raw['skin'].sum(1)
    if not np.isfinite(raw['skin']).all() or np.any(raw['skin']<0) or np.any(raw_sums<=0):raise ValueError('Invalid dense prediction')
    normalization={'raw_row_sum_min':float(raw_sums.min()),'raw_row_sum_max':float(raw_sums.max()),
                   'method':'Normalize each dense row before LBS, matching normalized binding semantics; saved raw prediction remains unchanged.'}
    raw={**raw,'skin':raw['skin']/raw_sums[:,None]}
    aligned,export_rows,columns,row_report=correspondence(raw,exported_reference)
    reference=replace(exported_reference,verts_world=aligned,verts_arm=exported_reference.world_to_arm(aligned),faces=raw['faces'],
                      weights=raw['skin'][:,columns],objects=[{'name':'prediction_surface','v_offset':0,'v_count':len(aligned)}])
    data=dict(np.load(OUT/'raw_transfer/rig_data.npz'))
    data.update(verts_world=reference.verts_world,verts_arm=reference.verts_arm,faces=reference.faces,weights=reference.weights,objects=np.str_(json.dumps(reference.objects)))
    np.savez_compressed(OUT/'evaluation_reference.npz',**data)
    if not np.allclose(reference.arm_world,np.eye(4),atol=1e-6):raise ValueError('Expected identity armature')
    semantic=json.loads((OUT/'semantic_map.json').read_text())
    adapter=replace(reference,bone_names=[semantic['names'].get(n,n) for n in reference.bone_names])
    mapping=json.loads(Path('profiles/salvage-direct-soldier-run.json').read_text())
    mapping['bones']={k:v for k,v in mapping['bones'].items() if k in adapter.bone_names}
    source=dict(np.load(SOURCE))
    local,root,retarget_report=retarget(adapter,source,mapping['bones'],mapping['segments'],mapping['left_hips'])
    np.savez_compressed(OUT/'exemplar.npz',local=local,root=root,period_frames=source['period_frames'],bone_names=np.array(reference.bone_names))
    local,root=CyclicExemplar(OUT/'exemplar.npz',reference).sample(85,42,0)
    R,t=fk(reference,local,root)
    # Same fixed registration for every candidate; raw geometric rigid-foot envelope.
    low=[]
    for side,sign in [('L',1),('R',-1)]:
        foot=adapter.bone_names.index(side+'_Foot');ids=(sign*reference.verts_arm[:,0]>0)&(reference.verts_arm[:,2]<=.06)
        v=np.einsum('tij,vj->tvi',R[:,foot],reference.verts_arm[ids]-reference.heads[foot])+t[:,foot,None]+reference.heads[foot]
        low.append(v[:,:,2].min())
    lift=-float(min(low));root[:,2]+=lift;R,t=fk(reference,local,root)
    np.savez_compressed(OUT/'motion.npz',R=R,t=t,fps=60.,bone_names=np.array(reference.bone_names))
    bvh.write(build_bvh(reference,R,t,60.),OUT/'motion.bvh')
    profile={'version':1,'provenance':'Explicit predicted-joint correspondence; fixed independent probes, no fitting to weights.',
             'chains':[{'name':s+'_'+limb,'bones':[s+'_'+n for n in chain],'axis':[1,0,0] if limb=='leg' else [0,0,1]}
                       for s in ['L','R'] for limb,chain in [('leg',['Thigh','Calf','Foot']),('arm',['Upperarm','Forearm','Hand'])]]}
    probe_local,names=probe_poses(adapter,profile);pR,pt=fk(reference,probe_local,np.zeros((len(probe_local),3)))
    np.savez_compressed(OUT/'probes.npz',R=pR,t=pt,names=names)
    rest=reference.verts_world;x,y,z=rest.T
    surface,topology=seam_surface(raw['vertices'],raw['faces'],raw['skin'])
    inverse=surface['render_to_surface']
    seam_groups=[np.flatnonzero(inverse==i) for i in np.flatnonzero(np.bincount(inverse)>1)]
    regions={'whole':np.ones(len(rest),bool),'left_leg':(x>0)&(z<.34),'right_leg':(x<0)&(z<.34),
             'left_boot':(x>0)&(z<.13),'right_boot':(x<0)&(z<.13),'crotch':(abs(x)<.065)&(z>.16)&(z<.34),
             'arms':(abs(x)>.2)&(z>.34),'head':z>.6}
    np.savez_compressed(OUT/'regions.npz',**regions)
    report={'input_hashes':{str(p):sha256(p) for p in [SOURCE,OUT/'semantic_map.json',OUT/'prediction_raw.npz',OUT/'prediction_post.npz',OUT/'motion.npz',OUT/'probes.npz',OUT/'regions.npz',Path(__file__)]},
            'row_mapping':row_report,'normalization':normalization,'retarget':retarget_report,'floor_lift':lift,'seam_topology':topology,'variants':{},
            'scope':'Fixed generated skeleton, source action, probes and geometry-selected regions; no inference resampling or weight repairs.'}
    dense_vertices={}
    for name,skin in [('raw_dense',raw['skin']),('raw_four',top_four(raw['skin'])),('post_dense',post['skin']),('post_four',top_four(post['skin']))]:
        folder=OUT/name;folder.mkdir(exist_ok=True);weights=skin[:,columns]
        if not np.isfinite(weights).all() or not np.allclose(weights.sum(1),1,atol=1e-5):raise ValueError('Invalid weights')
        rig=replace(reference,weights=weights.astype(float));vertices=motion_vertices(rig,R,t);pv=motion_vertices(rig,pR,pt)
        np.savez_compressed(folder/'evaluated.npz',verts=vertices,probe_verts=pv,fps=60.)
        data=dict(np.load(OUT/'evaluation_reference.npz'));data['weights']=weights;np.savez_compressed(folder/'rig_data.npz',**data)
        pose_sheet(rig,{'verts':vertices[[0,7,14,21,28,35]],'names':['run '+str(i) for i in [0,7,14,21,28,35]],'front':np.array([0,-1,0])},folder/'run_sheet.png')
        ids=[0,2,4,7,9,12,14,17,19]
        pose_sheet(rig,{'verts':pv[ids],'names':[names[i] for i in ids],'front':np.array([0,-1,0])},folder/'probe_sheet.png')
        entry={'run':strain_metrics(rig,vertices,regions),'probes':strain_metrics(rig,pv,regions),
               'edge_supported_seams_run':coincidence(weights,vertices,seam_groups,rig.diag),
               'edge_supported_seams_probes':coincidence(weights,pv,seam_groups,rig.diag),
               'max_influences':int((weights>0).sum(1).max())}
        kind=name.split('_')[0]
        if name.endswith('dense'):dense_vertices[kind]=vertices
        else:
            delta=np.linalg.norm(vertices-dense_vertices[kind],axis=-1)/rig.diag*100
            entry['compression_vertex_delta_pct_diag']={'peak':float(delta.max()),'p95':float(np.percentile(delta,95))}
            entry['discarded_mass']={'peak':float((1-np.sort((raw if kind=='raw' else post)['skin'],axis=1)[:,-4:].sum(1)).max())}
            patch_skin(OUT/'raw_transfer.glb',folder/'rigged.glb',exported_reference,weights[export_rows])
            entry['surface_preservation']=compare_surface(OUT/'raw_transfer.glb',folder/'rigged.glb')
        report['variants'][name]=entry;dump(OUT/'evaluation.json',report)
        print(name,'run peak',entry['run']['whole']['peak_pct'],'probe peak',entry['probes']['whole']['peak_pct'],flush=True)
    report['actual_export_weights']={}
    for name in ['raw_transfer','raw_native','post_transfer','post_native']:
        exported=load_rig(OUT/name/'rig_data.npz')
        _,rows,cols,identity=correspondence(raw,exported)
        prediction=raw if name.startswith('raw') else post
        expected=top_four(prediction['skin'])[rows][:,cols]
        report['actual_export_weights'][name]={'correspondence':identity,
            'max_weight_difference_from_direct_top_four':float(abs(exported.weights-expected).max())}
    report['status']='diagnostic_needs_visual_review';dump(OUT/'evaluation.json',report)


if __name__=='__main__':main()
