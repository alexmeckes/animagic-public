"""Frozen SAM human fall -> existing Salvage rig; no inferred motion regeneration."""
from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
from animagic.pose_decode import decode_joints
OUT=ROOT/'experiments/out/salvage_sam_fall'
SOURCE=ROOT/'experiments/out/sam_body4d/human-fall-root'
RIG=ROOT/'runs/salvage-conditioned-tumble/rig/rig_data.npz'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2)+'\n')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def head_rotation(k):
    left=unit(k[:,3]-k[:,4]);forward=k[:,0]-(k[:,3]+k[:,4])/2
    forward=unit(forward-(forward*left).sum(-1)[:,None]*left)
    up=unit(np.cross(forward,left));back=np.cross(up,left)
    return np.stack([left,back,up],-1)
def skin(r,R,P):
    result=np.zeros((len(R),len(r.verts_arm),3))
    for j in range(r.n_bones):result+=r.weights[None,:,j,None]*(np.einsum('tij,vj->tvi',R[:,j],r.verts_arm-r.heads[j])+P[:,j,None])
    return result

def transfer(r,desired,headR,source_rest,source_root):
    # Only one constant heading alignment, never a per-frame upright correction.
    left=source_rest[1]-source_rest[5];left[2]=0;left=unit(left)
    Q=np.stack([left,np.cross([0,0,1],left),[0,0,1]],0)
    desired=desired@Q.T;source_rest=source_rest@Q.T
    legs=[(1,2),(2,3),(5,6),(6,7)]
    scale=sum(np.linalg.norm(r.heads[b]-r.heads[a]) for a,b in legs)/sum(np.linalg.norm(source_rest[b]-source_rest[a]) for a,b in legs)
    desired=desired-desired[:,0,None]+r.heads[0]+((source_root-source_root[0])@Q.T*scale)[:,None]
    decoded=decode_joints(r.heads,r.parents,desired)
    decoded['R'][:,17]=Q@headR
    # Leaf orientations inherit parents except the head, whose facial frame is observed/inferred.
    R=decoded['R'];P=decoded['position'];V=skin(r,R,P)
    lift=-float(V[0,:,2].min());P[:,:,2]+=lift;V[:,:,2]+=lift
    expected=np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1)
    actual=np.linalg.norm(P[:,1:]-P[:,r.parents[1:]],axis=-1)
    segments=[(1,2),(2,3),(3,4),(5,6),(6,7),(7,8),(13,14),(14,15),(19,20),(20,21)]
    errors={f'{r.bone_names[a]}->{r.bone_names[b]}':float(np.degrees(np.arccos(np.clip((unit(P[:,b]-P[:,a])*unit(desired[:,b]-desired[:,a])).sum(-1),-1,1))).max()) for a,b in segments}
    return R,P,V,dict(scale=float(scale),constant_yaw_matrix=Q.tolist(),opening_only_vertical_registration=lift,bone_length_max_error=float(abs(actual-expected).max()),limb_direction_max_error_degrees=errors,raw_target_min_z=float(V[:,:,2].min()),raw_target_ending_min_z=float(np.median(V[-24:,:,2].min(1))))

def main():
    global OUT,SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['fall','roll','jump-turn'],default='fall');parser.add_argument('--source-case',choices=['human-roll-root','human-roll-trajectory-bounded','human-jump-turn','human-jump-turn-trajectory-bounded']);args=parser.parse_args()
    if args.case=='roll':
        OUT=ROOT/'experiments/out/salvage_sam_roll';SOURCE=ROOT/'experiments/out/sam_body4d/human-roll-root'
    if args.case=='jump-turn':
        OUT=ROOT/'experiments/out/salvage_sam_jump_turn';SOURCE=ROOT/'experiments/out/sam_body4d/human-jump-turn'
    if args.source_case:
        assert (args.case=='roll' and args.source_case.startswith('human-roll')) or (args.case=='jump-turn' and args.source_case.startswith('human-jump-turn')),'Source override must match action.'
        SOURCE=ROOT/'experiments/out/sam_body4d'/args.source_case
        assert json.loads((SOURCE/'workflow-review.json').read_text()).get('proceed_to_diagnostic_salvage_transfer'),'Source must have a current diagnostic transfer review.'
    OUT.mkdir(exist_ok=True);assert not (OUT/'fall.npz').exists(),'Preserve previous transfer.'
    r=load_rig(RIG)
    save('protocol.json',dict(date='2026-09-15',target='Original Salvage character and existing conditioned SkinTokens rig',path='Human AI video -> SAM-Body4D -> clip camera -> '+('bounded clip root solve' if args.source_case and args.source_case.endswith('trajectory-bounded') else ('raw first-output baseline' if args.case=='jump-turn' else 'root-only smoothing'))+' -> geometric proportion transfer',source_review_sha256=sha(SOURCE/'workflow-review.json'),rig_sha256=sha(RIG),rig_glb_sha256=sha(RIG.with_name('rigged.glb')),hypothesis='Independent human motion retains the action when transferred to Salvage proportions.',constraints=['One fixed landmark mapping','No new GPU or SkinTokens','No posture bias, IK contact solve or skin edits','Camera-up is the display up prior; no calibrated gravity claim','Constant initial foot registration, root displacement scaled by leg lengths'],limits=['Spine/clavicle/head pivots interpolated from sparse landmarks','Leaf hands/toes inherit parent roll; no finger rig','No full pose/contact qualification or generalization claim']))
    for name,h in json.loads((SOURCE/'raw-manifest.json').read_text()).items():assert sha(SOURCE/name)==h
    raw=[dict(np.load(f)) for f in sorted((SOURCE/'output/raw/1').glob('*.npz'))]
    camera_to_z=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    K=np.stack([a['pred_keypoints_3d']+a['pred_cam_t'] for a in raw])@camera_to_z.T
    H=K[:,[9,10]].mean(1);N=K[:,69];ears=K[:,[3,4]].mean(1)
    desired=np.zeros((len(K),22,3));desired[:,0]=H
    direct={1:9,2:11,3:13,5:10,6:12,7:14,13:5,14:7,15:62,19:6,20:8,21:41}
    for j,k in direct.items():desired[:,j]=K[:,k]
    desired[:,4]=K[:,[15,16]].mean(1);desired[:,8]=K[:,[18,19]].mean(1)
    for j in [9,10,11,16]:
        fraction=(r.heads[j,2]-r.heads[0,2])/(r.heads[16,2]-r.heads[0,2]);desired[:,j]=H+fraction*(N-H)
    desired[:,17]=N+.5*(ears-N)
    for clav,shoulder,k in [(12,13,5),(18,19,6)]:
        mid=K[:,[5,6]].mean(1);ratio=abs((r.heads[clav,0]-r.heads[0,0])/(r.heads[shoulder,0]-r.heads[0,0]));desired[:,clav]=mid+ratio*(K[:,k]-mid)
    source_rest=np.median(desired[:12],axis=0)
    R,P,V,audit=transfer(r,desired,head_rotation(K),source_rest,H)
    np.savez_compressed(OUT/'fall.npz',R=R,position=P,fps=24.,bone_names=r.bone_names)
    np.savez_compressed(OUT/'fall-geometry.npz',vertices=V,faces=r.faces)
    # Human preview receives the same one-time yaw, scale and registration as the motion.
    Q=np.array(audit['constant_yaw_matrix']);s=audit['scale']
    human=np.stack([a['pred_vertices']+a['pred_cam_t'] for a in raw])@camera_to_z.T
    human=(human-H[0])@Q.T*s+r.heads[0];human[:,:,2]+=audit['opening_only_vertical_registration']
    np.savez_compressed(OUT/'human.npz',vertices=human,faces=np.load(SOURCE/'output/faces.npy'),fps=24.)
    # Existing known-run control through this same geometric transfer stage.
    cp=ROOT/'experiments/out/motion_first_diagnostic/known_run/human.npz';known=np.load(cp)
    rest=np.load(cp.parents[1]/'mannequin.npz')['heads']
    KR,KP,KV,ka=transfer(r,known['position'],known['R'][:,17],rest,known['position'][:,0])
    np.savez_compressed(OUT/'known-run.npz',R=KR,position=KP,fps=known['fps'],bone_names=r.bone_names)
    # Exact bind-pose control for the common decoder.
    bind=decode_joints(r.heads,r.parents,r.heads[None])
    bind_error=float(abs(bind['position'][0]-r.heads).max());assert bind_error<1e-8
    assert audit['bone_length_max_error']<1e-8 and max(audit['limb_direction_max_error_degrees'].values())<.01
    save('transfer-audit.json',dict(fall=audit,known_run=ka,known_run_source_sha256=sha(cp),bind_pose_position_max_error=bind_error,frames=len(K),fps=24,limits='Geometric direction/length checks are not skin, contact or performance acceptance. Native head frame inferred from face landmarks.'))
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
