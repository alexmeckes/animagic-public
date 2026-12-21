"""One bounded foot-jitter cleanup of the frozen geometric raccoon recovery."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
from scipy.signal import butter,sosfiltfilt
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from smooth_sam_game_suite import reconstruct
from transfer_sam_salvage import skin
BASE=ROOT/'experiments/out/raccoon_mocap_walk';OUT=ROOT/'experiments/out/raccoon_mocap_feet_smooth'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def continuous(matrix):
    q=Rotation.from_matrix(matrix).as_quat()
    for i in range(1,len(q)):
        if q[i]@q[i-1]<0:q[i]*=-1
    return q
def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--bound-paw-displacement',action='store_true');args=parser.parse_args()
    if args.bound_paw_displacement:OUT=ROOT/'experiments/out/raccoon_mocap_feet_bounded'
    OUT.mkdir(exist_ok=False)
    r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');z=np.load(BASE/'geometric/motion.npz');R=z['R'];P=z['position'];height=float(np.ptp(r.verts_arm[:,2]))
    chains={name:[r.bone_names.index(f'bone_{j}') for j in range(start,start+5)] for name,start in [('front_left',16),('front_right',21),('hind_left',26),('hind_right',31)]}
    active=sorted(sum(chains.values(),[]));fixed=sorted(set(range(r.n_bones))-set(active));times=np.arange(len(R))/24;dense=np.arange(2*(len(R)-1)+1)/48
    protocol=dict(date='2026-09-15',path='Post-recovery cleanup of nonhuman video reconstruction',user_feedback='User said the raccoon was not that bad and requested smoother feet; this is not production acceptance.',hypothesis='Local leg rotation jitter can be reduced without suppressing the recovered gait.',method='One zero-phase second-order Butterworth filter at 3 Hz on hemisphere-continuous local quaternions, normalize, cap edits at 10 degrees; cubic quaternion interpolation only on legs. Baseline uses SLERP. Compare native-key filtering separately from interpolation.',parameters=dict(cutoff_hz=3,order=2,local_rotation_cap_degrees=10,source_fps=24,output_fps=48),protected='Body, head, tail, root, skin and action timing; only four leg chains changed. No floor/contact solve or forced loop.',gates=dict(paw_native_displacement_max_over_height=.08,paw_native_displacement_p95_over_height=.04,walk_range_ratio_min=.85,paw_surface_jerk_p95_ratio_max=.85),budget='One candidate, no sweep. Preserve failed metrics and raw baseline.',hashes={'baseline':sha(BASE/'geometric/motion.npz'),'rig':sha(ROOT/'runs/raccoon-fresh/rig/rig_data.npz'),'script':sha(Path(__file__))},chains=chains)
    if args.bound_paw_displacement:
        protocol['hypothesis']='Rotation-only caps missed the paw-displacement bound. Limit each whole leg correction by a conservative kinematic displacement bound; use one constant gain per leg to avoid new framewise jitter.'
        protocol['parameters']['paw_displacement_bound_height']=.03
        protocol['preceding_attempt']='raccoon_mocap_feet_smooth: rejected displacement bounds, retained unchanged. This is one analytically bounded fallback, no parameter sweep.'
    save('protocol.json',protocol)
    local=np.stack([R[:,j] if p<0 else R[:,p].transpose(0,2,1)@R[:,j] for j,p in enumerate(r.parents)],axis=1);clean=local.copy();corrections={}
    sos=butter(2,3,fs=24,output='sos')
    for j in active:
        q=continuous(local[:,j]);filtered=sosfiltfilt(sos,q,axis=0);filtered/=np.linalg.norm(filtered,axis=1,keepdims=True)
        rotation=Rotation.from_quat(q);delta=(rotation.inv()*Rotation.from_quat(filtered)).as_rotvec();angle=np.linalg.norm(delta,axis=1);delta*=np.minimum(1,np.radians(10)/np.maximum(angle,1e-12))[:,None]
        clean[:,j]=(rotation*Rotation.from_rotvec(delta)).as_matrix();corrections[r.bone_names[j]]=float(np.degrees(np.linalg.norm(delta,axis=1)).max())
    gains={}
    if args.bound_paw_displacement:
        for name,chain in chains.items():
            patch=np.flatnonzero(r.weights[:,chain[-3:]].sum(1)>.55)
            bound=np.zeros((len(R),len(patch)))
            deltas={}
            for j in chain:
                delta=(Rotation.from_matrix(local[:,j]).inv()*Rotation.from_matrix(clean[:,j])).as_rotvec();deltas[j]=delta
                # Triangle inequality bounds every descendant skinned point's
                # lever arm by rest segment lengths plus its bone-local offset.
                lever=np.zeros(len(patch))
                for k in chain[chain.index(j):]:
                    path=0.;node=k
                    while node!=j:
                        path+=np.linalg.norm(r.heads[node]-r.heads[r.parents[node]]);node=r.parents[node]
                    lever+=r.weights[patch,k]*(path+np.linalg.norm(r.verts_arm[patch]-r.heads[k],axis=1))
                bound+=np.linalg.norm(delta,axis=1)[:,None]*lever
            gain=min(1.,.03*height/max(float(bound.max()),1e-12));gains[name]=gain
            for j,delta in deltas.items():
                clean[:,j]=(Rotation.from_matrix(local[:,j])*Rotation.from_rotvec(delta*gain)).as_matrix();corrections[r.bone_names[j]]*=gain
    Rc,Pc=reconstruct(r,clean,P[:,0]);np.savez_compressed(OUT/'cleaned-keys.npz',R=Rc,position=Pc,fps=24.)
    Lb=np.empty((len(dense),r.n_bones,3,3));Ls=Lb.copy()
    for j in range(r.n_bones):
        Lb[:,j]=Slerp(times,Rotation.from_matrix(local[:,j]))(dense).as_matrix()
        Ls[:,j]=Rotation.from_quat(CubicSpline(times,continuous(clean[:,j]),bc_type='natural')(dense)).as_matrix() if j in active else Lb[:,j]
    root=np.stack([np.interp(dense,times,P[:,0,k]) for k in range(3)],axis=-1)
    Rb,Pb=reconstruct(r,Lb,root);Rs,Ps=reconstruct(r,Ls,root)
    for name,rot,pos in [('baseline',Rb,Pb),('smooth',Rs,Ps)]:
        (OUT/name).mkdir();np.savez_compressed(OUT/name/'motion.npz',R=rot,position=pos,fps=48.)
    assert np.max(abs(Rs[:,fixed]-Rb[:,fixed]))<1e-12;assert np.max(abs(Ps[:,fixed]-Pb[:,fixed]))<1e-12
    assert np.max(abs(Pb[::2]-P))<1e-10
    Vb=skin(r,Rb,Pb);Vs=skin(r,Rs,Ps)
    def stats(v):
        a=np.linalg.norm(np.diff(v,n=2,axis=0)*48**2,axis=-1)/height;j=np.linalg.norm(np.diff(v,n=3,axis=0)*48**3,axis=-1)/height
        return dict(acceleration_p95=float(np.percentile(a,95)),jerk_p95=float(np.percentile(j,95)))
    report={};passed=True
    for name,chain in chains.items():
        patch=np.flatnonzero(r.weights[:,chain[-3:]].sum(1)>.55);assert len(patch)>0
        old=stats(Vb[:,patch]);new=stats(Vs[:,patch]);displacement=np.linalg.norm(Vs[::2,patch]-Vb[::2,patch],axis=-1)/height
        ranges=lambda v:float(np.linalg.norm(np.ptp(v[:240,patch].mean(1),axis=0)))
        ratio=ranges(Vs)/ranges(Vb);jerkratio=new['jerk_p95']/old['jerk_p95']
        tests=dict(displacement_max=bool(displacement.max()<=.08),displacement_p95=bool(np.percentile(displacement,95)<=.04),range=bool(ratio>=.85),jerk=bool(jerkratio<=.85));passed &= all(tests.values())
        report[name]=dict(vertices=len(patch),indices=patch.tolist(),baseline=old,smooth=new,jerk_ratio=jerkratio,walk_range_ratio=ratio,native_displacement_max_over_height=float(displacement.max()),native_displacement_p95_over_height=float(np.percentile(displacement,95)),minimum_surface_z_change=float(Vs[:,patch,2].min()-Vb[:,patch,2].min()),checks=tests)
    lengths=np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1);err=np.max(abs(np.linalg.norm(Ps[:,1:]-Ps[:,r.parents[1:]],axis=-1)-lengths));assert err<1e-10
    save('metrics.json',dict(technical_status='passed',bounded_cleanup_gates='passed' if passed else 'failed',regions=report,constant_leg_gains=gains,max_local_correction_degrees=corrections,bone_length_max_error=float(err),protected_nonlimb_changes=0,limitations='Temporal proxies do not measure true motion accuracy. Inferred foot patches; no calibrated floor, support labels, or contact-speed claim. No held-out/generalization test.'))
    print(json.dumps(dict(gates='passed' if passed else 'failed',regions={n:{k:v for k,v in x.items() if k not in ['indices','baseline','smooth']} for n,x in report.items()}),indent=2))
if __name__=='__main__':main()
