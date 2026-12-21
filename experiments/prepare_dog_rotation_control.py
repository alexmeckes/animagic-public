"""Known geometry controls; truth stays local and is never supplied to inference."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig
OUT = ROOT / 'experiments/out/dog_actionmesh_rotation_control'
SOURCE = ROOT / 'experiments/out/dog_actionmesh_turn_hop'
CASES = ['articulation', 'rotation', 'combined']


def main():
    assert not (OUT/'truth.npz').exists(), 'Preserve frozen controls'
    r = load_rig(SOURCE/'skeletal/rig_data.npz')
    mesh = np.load(SOURCE/'original-mesh.npz')
    rest = mesh['vertices'].astype(float)
    dist, ix = cKDTree(r.verts_world).query(rest)
    assert dist.max() < 1e-5
    t = np.arange(31)/6
    # A modest flex and return is a controlled articulation probe, not a jump
    # or a contact-qualified game animation. It has no inferred motion target.
    phase = np.clip((t-.75)/3.5, 0, 1)
    flex = np.sin(np.pi*phase)**2
    angles = np.zeros((31, r.n_bones, 3))
    bends = {'bone_9': 18, 'bone_10': -24, 'bone_13': 18, 'bone_14': -24,
             'bone_21': -14, 'bone_22': 20, 'bone_26': -14, 'bone_27': 20}
    for name, degrees in bends.items():
        angles[:, r.bone_names.index(name), 0] = np.deg2rad(degrees)*flex
    local = Rotation.from_euler('xyz', angles.reshape(-1,3)).as_matrix().reshape(31,-1,3,3)
    rotations, positions = [], []
    for j, parent in enumerate(r.parents):
        if parent < 0:
            rotations.append(local[:,j]); positions.append(np.broadcast_to(r.heads[j], (31,3)))
        else:
            rotations.append(rotations[parent] @ local[:,j])
            positions.append(positions[parent] + np.einsum('fij,j->fi', rotations[parent], r.heads[j]-r.heads[parent]))
    v = np.zeros((31,len(r.verts_arm),3))
    for j in range(r.n_bones):
        v += r.weights[None,:,j,None]*(np.einsum('fij,vj->fvi', rotations[j], r.verts_arm-r.heads[j])+positions[j][:,None])
    articulation = r.arm_to_world(v)[:,ix]
    # Preserve original UV-split rest coordinates, including tiny rig mapping offsets.
    articulation += rest-articulation[0]
    pivot = r.arm_to_world(r.heads[[0]])[0]
    q = np.clip((t-2.4)/1.1, 0, 1)
    yaw = np.deg2rad(150)*(q*q*(3-2*q))
    Q = Rotation.from_euler('z', yaw[:, None]).as_matrix()
    rotate = lambda x: np.einsum('fij,fvj->fvi', Q, x-pivot)+pivot
    sequences = dict(articulation=articulation, rotation=rotate(np.broadcast_to(rest,articulation.shape)), combined=rotate(articulation))
    for name, points in sequences.items():
        folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'truth.npz', vertices=points, faces=mesh['faces'], seconds=t, root_rotation=Q if name!='articulation' else np.broadcast_to(np.eye(3),Q.shape), pivot=pivot)
        assert np.max(np.abs(points[0]-rest)) < 1e-10
    # Combined input differs from articulation only by the declared rigid motion.
    assert np.max(np.abs(np.einsum('fji,fvj->fvi',Q,sequences['combined']-pivot)+pivot-articulation)) < 1e-10
    e=np.unique(np.sort(np.concatenate([mesh['faces'][:,[0,1]],mesh['faces'][:,[1,2]],mesh['faces'][:,[2,0]]]),axis=1),axis=0)
    L=np.linalg.norm(rest[e[:,0]]-rest[e[:,1]],axis=1);valid=L>1e-6;e=e[valid];L=L[valid]
    strain={}
    for name,v in sequences.items():
        ratio=np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=-1)/L
        strain[name]=dict(max_abs_log_ratio=float(np.max(np.abs(np.log(ratio)))),abs_log_ratio_p95=float(np.percentile(np.abs(np.log(ratio)),95)))
    assert strain['rotation']['max_abs_log_ratio'] < 1e-8
    np.savez_compressed(OUT/'truth.npz',rest=rest,faces=mesh['faces'],angles=angles,seconds=t,yaw=yaw,pivot=pivot)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=dict(date='2026-09-18',status='prepared_needs_input_review',cases=CASES,frames=31,fps=6,seed=44,
        controls='Same original textured dog, exact opening pose, camera, common conditioning crop, generated anchor, seed, Stage I stride15 and Stage II stride8. Only rigid yaw and local leg rotations differ.',
        articulation=dict(bone_x_rotations_degrees=bends,envelope='sin(pi*clip((t-.75)/3.5,0,1))^2',limits='Synthetic limb-flex probe, not anatomical/contact/game animation qualification; existing binding retained.'),
        rotation='150deg positive Z, smoothstep 2.4–3.5s about fixed pelvis; held otherwise.',
        budget=dict(anchor_generations=1,stage1_inferences=3,stage2_decodes=3,quality_sweeps=0,max_gpu_job_seconds=2100),
        inference_truth_separation='Only rendered RGBA and settings uploaded. Mesh/joints/angles and exact camera/geometry remain local for evaluation.',
        preprocessing='Exact rendered alpha bypasses segmentation ambiguity. Integer silhouette-centering and shared crop across all three cases; preserve offsets. Native image preprocessing shared across all 93 images, then reused unchanged.',
        metrics=['Per-frame edge strain and rigid-fit residual against shared recovered anchor','Estimated whole-body rotation versus known yaw after fixed initial coordinate alignment','Registered nearest-surface distance to truth; shape mismatch reported separately from temporal error','Per-window predictions and first-write ownership; no causal handoff claim from timing alone'],
        limits=['One seed and one character; no universal generalization claim.','Known render controls differ from AI video and do not isolate segmentation.','Same window schedule in all controls; window contribution needs a separate timing intervention.','TypeSafe skill consulted; deterministic controls and geometry need no TypeSafe inference.'],
        pipeline_sha256='0934b6801676a9e6f188e5b07450109e0c3359c10fa1230a9b9c69f056fd50f2',
        truth_strain=strain,hashes={str(p.relative_to(ROOT)):sha(p) for p in [SOURCE/'original-generated.glb',SOURCE/'skeletal/rig_data.npz',OUT/'truth.npz',Path(__file__)]})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(strain,indent=2))


if __name__=='__main__':main()
