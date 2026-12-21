"""One phase-limited, fixed-parameter temporal cleanup on the saved rig animation."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import convolve1d
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin
BASE=ROOT/'experiments/out/salvage_sam_roll'
OUT=ROOT/'experiments/out/salvage_sam_roll_end_cleanup'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n')
def magnitudes(m):return np.degrees(Rotation.from_matrix(m.reshape(-1,3,3)).magnitude()).reshape(m.shape[:-2])
def temporal(R,P,V,lo):
    velocity=Rotation.from_matrix((R[1:]@R[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(len(R)-1,-1,3)
    acceleration=np.diff(velocity,axis=0)[lo:]
    return dict(max_rotation_step_deg=float(np.degrees(np.linalg.norm(velocity[lo:],axis=-1)).max()),angular_acceleration_rms=float(np.sqrt(np.mean(acceleration**2))),root_step_max=float(np.linalg.norm(np.diff(P[:,0],axis=0)[lo:],axis=1).max()),vertex_acceleration_rms=float(np.sqrt(np.mean(np.diff(V,n=2,axis=0)[lo:]**2))))
def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'animation.npz').exists(),'Preserve the existing trial'
    rig=load_rig(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz');a=np.load(BASE/'fall-floor.npz');R=a['R'];P=a['position'];T=len(R)
    protocol=dict(path='Novel-motion video reconstruction; local post-transfer temporal cleanup',baseline_sha256=sha(BASE/'fall-floor.npz'),baseline_preview_sha256=sha(BASE/'comparison.mp4'),baseline_blend_sha256=sha(BASE/'salvage-roll.blend'),rig_sha256=sha(ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'),script_sha256=sha(Path(__file__)),hypothesis='The final stand contains high-frequency local joint rotation noise; a short phase-limited filter can reduce it without erasing the action.',filter='Five-sample Gaussian sigma=1 in local rotation log charts and root position, nearest endpoint extension; quintic fade from frame 96 through 108',start_frame=96,full_weight_frame=108,unchanged_interval=[0,96],budget='One fixed-parameter candidate, no GPU, no skin edits, no parameter sweep',gates={'angular_acceleration_reduction_min':.30,'vertex_acceleration_reduction_min':.30,'max_global_rotation_change_deg':15,'max_vertex_displacement':.03,'max_root_displacement':.01,'minimum_mesh_z':-.0001},limits=['Reviewed late-phase scope is case-specific, not automatic phase detection.','Source timing remains 145 frames at 24FPS; one-shot, not a seamless crouch-to-stand loop.','No contact IK or skin deformation qualification.'])
    save('protocol.json',protocol)
    local=R.copy()
    for j,p in enumerate(rig.parents):
        if p>=0:local[:,j]=R[:,p].transpose(0,2,1)@R[:,j]
    kernel=np.exp(-.5*np.arange(-2,3,dtype=float)**2);kernel/=kernel.sum()
    # One tangent chart per joint is safe on this limited non-inverted ending.
    ref=local[120];rv=Rotation.from_matrix((ref.transpose(0,2,1)[None]@local[96:]).reshape(-1,3,3)).as_rotvec().reshape(T-96,rig.n_bones,3)
    smoothed=ref[None]@Rotation.from_rotvec(convolve1d(rv,kernel,axis=0,mode='nearest').reshape(-1,3)).as_matrix().reshape(T-96,rig.n_bones,3,3)
    alpha=np.clip((np.arange(T)-96)/12,0,1);alpha=alpha**3*(10-15*alpha+6*alpha**2)
    delta=Rotation.from_matrix((local[96:].transpose(0,1,3,2)@smoothed).reshape(-1,3,3)).as_rotvec().reshape(T-96,rig.n_bones,3)
    L=local.copy();L[96:]=local[96:]@Rotation.from_rotvec((delta*alpha[96:,None,None]).reshape(-1,3)).as_matrix().reshape(T-96,rig.n_bones,3,3)
    root=P[:,0].copy();filtered=convolve1d(root[96:],kernel,axis=0,mode='nearest');root[96:]+=(filtered-root[96:])*alpha[96:,None]
    NR=np.empty_like(R);NP=np.empty_like(P)
    for j,p in enumerate(rig.parents):
        NR[:,j]=L[:,j] if p<0 else NR[:,p]@L[:,j]
        NP[:,j]=root if p<0 else NP[:,p]+np.einsum('tij,j->ti',NR[:,p],rig.heads[j]-rig.heads[p])
    NR[:97]=R[:97];NP[:97]=P[:97]
    V0=skin(rig,R,P);V=skin(rig,NR,NP);lift=np.maximum(0,-V[:,:,2].min(1));lift[:97]=0
    NP[:,:,2]+=lift[:,None];V[:,:,2]+=lift[:,None]
    before=temporal(R,P,V0,96);after=temporal(NR,NP,V,96)
    rotchange=float(magnitudes(NR@R.transpose(0,1,3,2)).max());vchange=float(np.linalg.norm(V-V0,axis=-1).max());rootchange=float(np.linalg.norm(NP[:,0]-P[:,0],axis=-1).max())
    gates={'prefix_exact':np.array_equal(NR[:97],R[:97]) and np.array_equal(NP[:97],P[:97]),'angular_acceleration':after['angular_acceleration_rms']<=before['angular_acceleration_rms']*.7,'vertex_acceleration':after['vertex_acceleration_rms']<=before['vertex_acceleration_rms']*.7,'rotation_bound':rotchange<=15,'vertex_bound':vchange<=.03,'root_bound':rootchange<=.01,'floor_clearance':float(V.min(axis=(0,1))[2])>=-.0001}
    surface={}
    for side,ids in [('left',[3,4]),('right',[7,8])]:
        mask=rig.weights[:,ids].sum(1)>.5
        surface[side]={}
        for label,v in [('before',V0),('after',V)]:
            q=v[120:,mask];surface[side][label]={'max_material_step':float(np.linalg.norm(np.diff(q,axis=0),axis=-1).max()),'rms_material_step':float(np.sqrt(np.mean(np.diff(q,axis=0)**2))),'min_z':float(q[:,:,2].min())}
    metrics=dict(before=before,after=after,maximum_rotation_change_deg=rotchange,maximum_vertex_change=vchange,maximum_root_change=rootchange,extra_floor_lift_max=float(lift.max()),foot_material_motion_last_second=surface,checks=gates,numeric_pass=all(gates.values()))
    save('metrics.json',metrics);np.savez_compressed(OUT/'animation.npz',R=NR,position=NP,fps=24.,bone_names=a['bone_names'])
    save('user-feedback.json',dict(baseline_preview_sha256=protocol['baseline_preview_sha256'],verbatim='thats looking really good. thats rigged and animated on the right? I think if we can fix some of the studdering at the end its really not bad.',scope='Positive visual feedback on baseline with ending jitter outstanding; not candidate or engine acceptance.'))
    print(json.dumps(metrics,indent=2));assert all(gates.values()),'Candidate failed frozen gate; retain failure and stop before delivery.'
if __name__=='__main__':main()
