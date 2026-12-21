"""Verify this bounded control and bind the review to its exact artifacts."""
from pathlib import Path
import json
import py_compile
import shutil

import numpy as np

from experiments.salvage_arm_contact_control import Control,OUT,ROOT,VARIANTS
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump,sha

c=Control(); dense=np.load(OUT/'dense-motion.npz'); protocol=json.loads((OUT/'protocol.json').read_text())
for path,digest in protocol['hashes'].items():
    assert sha(ROOT/path)==digest,(path,'input changed')
truth=vertices(c.r,dict(R=dense['truth_R'],position=dense['truth_P']))
reg=np.load(ROOT/'experiments/out/salvage_walk_arm_intersection/regions.npz')
faceedges=np.concatenate([c.r.faces[:,[0,1]],c.r.faces[:,[1,2]],c.r.faces[:,[2,0]]])
edges=np.unique(np.sort(faceedges,axis=1),axis=0)
rest=np.linalg.norm(c.r.verts_arm[edges[:,0]]-c.r.verts_arm[edges[:,1]],axis=-1)
keep=rest>1e-5;edges,rest=edges[keep],rest[keep]
checks={}
for name in VARIANTS:
    G,P=dense[name+'_R'],dense[name+'_P'];V=vertices(c.r,dict(R=G,position=P))
    d=V-truth
    protected=dict(head=float(abs(d[:,c.dom==17]).max()),boots=float(abs(d[:,np.isin(c.dom,[3,4,7,8])]).max()))
    assert max(protected.values())==0
    strain=np.linalg.norm(V[:,edges[:,0]]-V[:,edges[:,1]],axis=-1)/rest
    err=max(float(abs(np.linalg.norm(P[:,j]-P[:,p],axis=-1)-np.linalg.norm(c.r.heads[j]-c.r.heads[p])).max())for j,p in enumerate(c.r.parents)if p>=0)
    assert err<1e-10
    ortho=float(abs(G@G.swapaxes(-1,-2)-np.eye(3)).max());assert ortho<1e-10
    checks[name]=dict(samples=len(G),protected_surface_error=protected,bone_length_max_error=err,rotation_orthogonality_max_error=ortho,
                      mesh_edge_ratio=dict(min=float(strain.min()),max=float(strain.max()),p01=float(np.percentile(strain,1)),p99=float(np.percentile(strain,99))))
dump(OUT/'subframe-validation.json',checks)
metrics=json.loads((OUT/'metrics.json').read_text())['variants'];tri=json.loads((OUT/'triangle-audit.json').read_text())
assert all(s['distal_pair_samples']==s['upperarm_pair_samples']==0 for s in tri['truth']['summary'].values())
criteria=protocol['criteria'];decisions={}
for name in VARIANTS[2:]:
    decisions[name]={}
    for side in ['near','far']:
        m=metrics[name]['sides'][side];v=m['visible']['heldout'];t=tri[name]['summary'][side]
        decisions[name][side]=dict(known_joint_pass=m['joint_rms_fraction_diagonal']<=criteria['recovery_joint_rms_fraction_diagonal'],
                                 known_rotation_pass=m['rotation_mean_deg']<=criteria['recovery_rotation_mean_deg'],
                                 excluded_visible_pass=(v['mean_px']<=criteria['excluded_visible_mean_px'] and v['missing']==0) if v['n'] else None,
                                 distal_crossings_pass=t['distal_pair_samples']==0,
                                 truth_start_preserved=m['joint_rms_fraction_diagonal']<=criteria['truth_start_joint_rms_fraction_diagonal'] if name=='truth_start_full' else None)
render=json.loads((OUT/'render-audit.json').read_text());assert len(render['checks'])==10
assert all(len(x['rendered_frames'])==64 and x['joint_max_error']<1e-5 for x in render['checks'])
media=json.loads((OUT/'media-validation.json').read_text());assert len(media)==6
assert all(x['decoded_frames']==64 for x in media.values())
scripts=[ROOT/'experiments'/s for s in ['salvage_arm_contact_control.py','check_salvage_arm_control_triangles.py','render_salvage_arm_control.py','review_salvage_arm_control.py','diagnose_salvage_arm_control_contacts.py','finalize_salvage_arm_control.py']]
for path in scripts:py_compile.compile(str(path),doraise=True)
dump(OUT/'summary.json',dict(status='rejected',export=False,technical_status='known_motion_recovery_failed',
    diagnostic_task='complete',criteria_results=decisions,
    findings=['Correct-start full objective introduces near forearm/body crossings at106/253times; truth had none in either arm category.',
              'Worst crossing triangles include excluded upperarm-dominant vertices. Two of six vertices sampled; penetrating boundary vertices omitted.',
              'Exact near-hand centroid observations do not uniquely recover arm3D; far hand unobserved throughout.',
              'Existing contact/action priors are not validated by this control; no solver defaults promoted.'],
    visual_review=dict(reviewer='Codex',date='2026-09-13',scope='Rendered phase sheets plus worst-frame mesh inspection, both cameras; all six normal/slow MP4s fully decoded. Not live engine playback.',decision='Diagnostic artifacts retained; motion recovery rejected. No user acceptance inferred.'),
    limits=['Static-body in-family arm calibration, not a walk or tumble; one character/trajectory.',
            'No new GPU/fal/SkinTokens job. Existing patched rig reused.',
            'Crossing audit covers saved arm/body regions, not complete scene collision or enclosed-volume proof.',
            'No loop, engine export, independent challenge poses or cross-character generalization validation.']))
review=ROOT/'docs/reviews/salvage-arm-contact-control.md'
if review.exists():shutil.copy2(review,OUT/'workflow-review.md')
paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='review-hashes.json']+scripts+[ROOT/'docs/animation-workflow.md',review]
dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in sorted(paths) if p.exists()})
print(json.dumps(dict(decisions=decisions,subframes=len(dense['times']),rendered_frames=640,validated_videos=len(media)),indent=2))
