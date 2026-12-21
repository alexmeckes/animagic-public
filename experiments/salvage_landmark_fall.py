"""One frozen, manually observed whole-sequence test; not an automatic detector.

Run prepare, controls, fit, then review. Existing outputs are never overwritten by
prepare/fit. Held-out pixel coordinates are not read by the optimization loss.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic import bvh
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.ik import axis_angle_to_matrix

OUT = ROOT / 'experiments/out/salvage_landmark_fall'
RIG = ROOT / 'runs/salvage-conditioned-tumble/rig/rig_data.npz'
GLB = RIG.with_name('rigged.glb')
SOURCE = ROOT / 'experiments/out/salvage_goofy_fall/reference.mp4'
CAMERA = ROOT / 'runs/salvage-conditioned-tumble/rig/turnaround/cameras.json'
BASE = ROOT / 'runs/salvage-conditioned-tumble/concepts/natural-fall-pipeline-integration--side--mocapanything--one-shot/stages/decode/ab68a34c138a-7dedd62a/motion.npz'
RAW = ROOT / 'experiments/out/salvage_mocapanything_upstream_controls/candidate/raw_prediction.npz'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_inputs():
    rig = load_rig(RIG)
    assert np.allclose(rig.arm_world, np.eye(4), atol=1e-6)
    camera = PinholeCamera.from_blender(json.loads(CAMERA.read_text())['cameras']['side_high'])
    z = np.load(BASE)
    local = z['R'].copy()
    for j, p in enumerate(rig.parents):
        if p >= 0:
            local[:, j] = np.swapaxes(z['R'][:, p], -1, -2) @ z['R'][:, j]
    # Inference selected floor(i * 120/64). Use actual image times, not its
    # nominal uniformly-spaced timestamps, then clamp the last unobserved frame.
    selected = (np.arange(len(local)) * 120 / len(local)).astype(int)
    t = np.minimum(np.arange(120), selected[-1])
    local = np.stack([Slerp(selected, Rotation.from_matrix(local[:, j]))(t).as_matrix()
                      for j in range(rig.n_bones)], axis=1)
    root = np.stack([np.interp(t, selected, z['position'][:, 0, k]) for k in range(3)], axis=-1)
    return rig, camera, local, root


def regions(rig):
    dom = rig.weights.argmax(1)
    v = rig.verts_arm
    groups = {name: np.flatnonzero(dom == rig.bone_names.index(bone))
              for name, bone in [('L_palm', 'L_Hand'), ('R_palm', 'R_Hand'),
                                 ('L_toe_surface', 'L_Toe'), ('R_toe_surface', 'R_Toe')]}
    head = dom == rig.bone_names.index('Head')
    groups['nose'] = np.flatnonzero(head & (v[:, 1] < v[head, 1].min() + .006))
    groups['crown'] = np.flatnonzero(head & (v[:, 2] > v[head, 2].max() - .008))
    return groups


def prepare():
    assert not (OUT / 'protocol.json').exists(), 'Frozen protocol already exists'
    rig, camera, _, _ = read_inputs()
    # Checked at 640x360; stored at native 1280x720. Joint locations under
    # clothing are estimates with broad radii, not directly observed bone heads.
    # Omitted points have unknown visibility/identity and contribute no target.
    data = {
      0: dict(crown=(332,26), nose=(284,70), L_Upperarm=(339,149), L_Forearm=(337,177), L_Hand=(333,204), L_palm=(331,221), L_Calf=(325,289), L_Foot=(322,310), L_toe_surface=(294,323)),
      15: dict(crown=(322,24), nose=(278,74), L_Upperarm=(342,148), L_Forearm=(353,179), L_Hand=(358,219), L_palm=(356,237), L_Calf=(276,273), L_Foot=(269,296), L_toe_surface=(236,298)),
      30: dict(crown=(286,23), nose=(241,70), L_Upperarm=(294,150), L_Forearm=(274,179), L_Hand=(252,202), L_palm=(240,219), R_Hand=(231,151), R_palm=(222,160), L_Calf=(306,289), L_Foot=(305,311), L_toe_surface=(275,321)),
      45: dict(crown=(215,94), nose=(178,152), L_Upperarm=(263,207), L_Forearm=(244,238), L_Hand=(225,265), L_palm=(203,265), R_Forearm=(183,210), R_Hand=(158,225), R_palm=(141,221), L_Calf=(394,251), L_Foot=(420,261), L_toe_surface=(423,282)),
      53: dict(crown=(194,176), L_Upperarm=(283,266), L_Forearm=(274,296), L_Hand=(249,322), L_palm=(226,335), R_Forearm=(200,275), R_Hand=(180,294), R_palm=(157,300), L_Calf=(408,251), L_Foot=(421,218), L_toe_surface=(449,222)),
      68: dict(crown=(246,136), nose=(214,190), L_Upperarm=(308,246), L_Forearm=(301,279), L_Hand=(284,303), L_palm=(264,300), R_Forearm=(209,250), R_Hand=(176,279), R_palm=(153,273), L_Calf=(418,264), L_Foot=(446,251), L_toe_surface=(466,263)),
      90: dict(crown=(243,161), nose=(212,226), L_Upperarm=(315,261), L_Forearm=(317,290), L_Hand=(297,311), L_palm=(276,320), R_Forearm=(204,272), R_Hand=(180,289), R_palm=(156,293), L_Calf=(418,265), L_Foot=(446,254), L_toe_surface=(463,273)),
      118: dict(crown=(243,161), nose=(212,226), L_Upperarm=(315,261), L_Forearm=(317,290), L_Hand=(297,311), L_palm=(276,320), R_Forearm=(204,272), R_Hand=(180,289), R_palm=(156,293), L_Calf=(418,265), L_Foot=(446,254), L_toe_surface=(463,273)),
      8: dict(crown=(329,25), nose=(281,70), L_Upperarm=(337,149), L_Forearm=(333,181), L_Hand=(323,214), L_palm=(320,232), L_Calf=(324,289), L_Foot=(322,310), L_toe_surface=(294,323)),
      38: dict(crown=(255,39), nose=(217,97), L_Upperarm=(271,153), L_Forearm=(236,172), L_Hand=(207,164), L_palm=(192,151), R_Hand=(204,132), R_palm=(182,122)),
      60: dict(crown=(221,148), nose=(199,218), L_Upperarm=(292,247), L_Forearm=(273,283), L_Hand=(253,315), L_palm=(236,326), R_Forearm=(206,270), R_Hand=(182,289), R_palm=(161,298), L_Calf=(415,271), L_Foot=(442,262), L_toe_surface=(464,283)),
      105: dict(crown=(243,161), nose=(212,226), L_Upperarm=(315,261), L_Forearm=(317,290), L_Hand=(297,311), L_palm=(276,320), R_Forearm=(204,272), R_Hand=(180,289), R_palm=(156,293), L_Calf=(418,265), L_Foot=(446,254), L_toe_surface=(463,273)),
    }
    heldout = [8, 38, 60, 105]
    groups = regions(rig)
    rows = []
    for frame, points in data.items():
        im = Image.open(OUT / f'source_frames/{frame:04d}.png').convert('RGB')
        draw = ImageDraw.Draw(im)
        for name, xy in points.items():
            surface = name in groups
            sigma = 14 if name in ('nose', 'crown') else 18 if surface else 28
            uv = [2*x for x in xy]
            rows.append(dict(frame=frame, seconds=frame/24, point=name, uv=uv, sigma_px=sigma,
                             split='heldout' if frame in heldout else 'fit',
                             evidence='visible surface proxy' if surface else 'inferred joint center in visible limb',
                             side_identity='near is L; far is R; inferred from source camera'))
            x, y = uv
            draw.ellipse((x-sigma, y-sigma, x+sigma, y+sigma), outline='orange', width=2)
            draw.line((x-5,y,x+5,y), fill='red', width=3)
            draw.line((x,y-5,x,y+5), fill='red', width=3)
            draw.text((x+5,y+3), name, fill='black', stroke_width=1, stroke_fill='white')
        im.save(OUT / f'source_frames/{frame:04d}_annotations.png')
    save(OUT/'annotations.json', dict(reviewer='Codex agent, manual image inspection',
         native_resolution=[1280,720], labels=rows,
         unknown='All omitted points, particularly far legs; no zero-filled targets. Surface centroids and clothing boundaries are approximate anatomical correspondences.'))
    save(OUT/'surface_regions.json', {k:v.tolist() for k,v in groups.items()})
    contacts = [dict(region='L_foot', start=0, end=8), dict(region='L_foot', start=28, end=32)]
    contacts += [dict(region=side+'_palm', start=a, end=b) for side in ['L','R'] for a,b in [(50,61),(74,119)]]
    save(OUT/'contacts.json', dict(intervals=contacts, boundaries='inclusive source frames',
        evidence='Agent-checked approximate support intervals; floor and contact patch are inferred. No contacts during brief hand lift. Held-out coordinates are excluded from the fit, not held-out contact timing.',
        floor_z=float(rig.verts_arm[:,2].min())))
    save(OUT/'protocol.json', dict(hypothesis='Checked native-frame landmarks plus contact-supported whole-sequence fitting can improve saved MoCapAnything motion on the frozen SkinTokens character.',
         path='novel-motion video reconstruction', inputs={str(p.relative_to(ROOT)):digest(p) for p in [RIG,GLB,SOURCE,CAMERA,BASE,RAW]},
         annotations_sha256=digest(OUT/'annotations.json'), contacts_sha256=digest(OUT/'contacts.json'),
         regions_sha256=digest(OUT/'surface_regions.json'), solver_sha256=digest(__file__),
         camera='Original 1280x720 side_high render camera; continued calibration through AI video is an assumption. No fit-time camera adjustment.',
         fit_frames=sorted(set(data)-set(heldout)), heldout_frames=heldout, frames=120, fps=24,
         iterations=500, lr=.025, optimizer='Adam, CPU float64, fixed seed 7',
         loss_weights=dict(observation=1., rotation_prior=.04, depth_prior=.04, root_depth_prior=.04,
                           position_acceleration=.03, rotation_acceleration=.015, contact_height=2.,
                           contact_velocity=.15, floor=.4, joint_bend=.1),
         comparison='Baseline resampled at actual selected source times; exact baseline bytes unchanged.',
         criteria='Candidate only if held-out median pixel error improves at least 20%; report all per-region regressions, physical bone lengths, floor/contact residual, material-point slide, accelerations, endpoint motion and both-view actual-mesh review. Pixel success does not approve 3D action.',
         stopping='One fixed 500-step fit. No hyperparameter sweep. Preserve unsuccessful candidate.',
         services='Saved GPU predictions and saved SkinTokens rig reused. This trial uses local CPU fitting and Blender diagnostics only.',
         limits=['Hand twist and hidden leg depth are not measured.', 'No independent 3D truth for this fall.',
                 'No skin optimization, detector training, default promotion or target-engine qualification.']))
    print('Prepared immutable observations and protocol', flush=True)


class Model:
    def __init__(self, rig, camera):
        self.rig, self.camera = rig, camera
        self.heads = torch.tensor(rig.heads, dtype=torch.float64)
        self.camR = torch.tensor(camera.R_wc, dtype=torch.float64)
        self.camt = torch.tensor(camera.t_wc, dtype=torch.float64)
        dom = rig.weights.argmax(1)
        self.groups = regions(rig)
        self.point_names = rig.bone_names + list(self.groups)
        # Exact linear averages of frozen LBS, including all original influences.
        coeff = rig.weights[:,:,None] * (rig.verts_arm[:,None,:]-rig.heads[None,:,:])
        self.coeff = torch.tensor(np.stack([coeff[ids].mean(0) for ids in self.groups.values()]))
        self.weights = torch.tensor(np.stack([rig.weights[ids].mean(0) for ids in self.groups.values()]))
        selected = np.unique(np.r_[np.linspace(0,len(dom)-1,512,dtype=int),
                                  *[np.flatnonzero(np.isin(dom,bs))[::4] for bs in ([15],[21],[3,4],[7,8])]])
        self.selected = selected
        self.sample_coeff = torch.tensor(coeff[selected])
        self.sample_weights = torch.tensor(rig.weights[selected])
        self.contact_ids = {name:np.flatnonzero(np.isin(dom[selected],bs)) for name,bs in
                            [('L_palm',[15]),('R_palm',[21]),('L_foot',[3,4]),('R_foot',[7,8])]}

    def fk(self, local, root):
        G, P = [], []
        for j,p in enumerate(self.rig.parents):
            if p < 0:
                G.append(local[:,j]); P.append(root)
            else:
                G.append(G[p] @ local[:,j])
                P.append(P[p] + (G[p] @ (self.heads[j]-self.heads[p])[:,None])[...,0])
        return torch.stack(G,1), torch.stack(P,1)

    @staticmethod
    def skin(G, P, coeff, weights):
        return torch.einsum('tjab,njb->tna',G,coeff) + torch.einsum('nj,tja->tna',weights,P)

    def evaluate(self, local, root):
        G,P = self.fk(local,root)
        anchors = self.skin(G,P,self.coeff,self.weights)
        return G,P,torch.cat([P,anchors],1),self.skin(G,P,self.sample_coeff,self.sample_weights)

    def project(self, points):
        cam = points @ self.camR.T + self.camt
        depth = (-cam[...,2]).clamp_min(.1)
        return torch.stack([self.camera.cx+self.camera.f_px*cam[...,0]/depth,
                            self.camera.cy-self.camera.f_px*cam[...,1]/depth],-1)


def controls():
    torch.set_num_threads(2)
    rig,cam,_,_ = read_inputs(); m=Model(rig,cam)
    T=8
    local = torch.eye(3,dtype=torch.float64).repeat(T,rig.n_bones,1,1)
    root = torch.tensor(rig.heads[0],dtype=torch.float64).repeat(T,1)
    root[:,1] += torch.linspace(0,.05,T)
    G,P,points,samples = m.evaluate(local,root)
    expected = rig.heads[None]+(root.numpy()-rig.heads[0])[:,None]
    fk_error=float(np.max(np.abs(P.numpy()-expected)))
    proj_error=float(np.max(np.abs(m.project(P).numpy()-cam.project(expected.reshape(-1,3)).reshape(T,-1,2))))
    skin_error=float(np.max(np.abs(samples.numpy()-(rig.verts_arm[m.selected][None]+(root.numpy()-rig.heads[0])[:,None]))))
    # A known translated trajectory with a wrong initialization must be recovered
    # from image observations. This checks camera/root gradients, not monocular
    # anatomical identifiability or novel-motion generalization.
    guess=(root+torch.tensor([.015,-.025,.025])).clone().requires_grad_()
    target=m.project(points).detach()
    opt=torch.optim.LBFGS([guess],max_iter=80,line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
    def closure():
        opt.zero_grad();pred=m.project(m.evaluate(local,guess)[2]);loss=(pred-target).square().mean();loss.backward();return loss
    opt.step(closure)
    root_error=float((guess-root).abs().max().detach())
    # Verify rotation gradients at identity and a nonzero pose.
    rv=torch.tensor([.03,-.02,.01],dtype=torch.float64,requires_grad=True)
    gradcheck=torch.autograd.gradcheck(axis_angle_to_matrix,(rv,))
    report=dict(fk_max=fk_error,projection_max_px=proj_error,skin_max=skin_error,
                recovered_known_root_max=root_error,rotation_gradcheck=bool(gradcheck),
                scope='Exact known projection/FK/LBS and translated-root control, not a 3D fall-recovery benchmark.')
    assert fk_error<1e-7 and proj_error<1e-7 and skin_error<1e-6 and root_error<1e-5 and gradcheck
    save(OUT/'controls.json',report);print(json.dumps(report),flush=True)


def fit():
    assert not (OUT/'candidate.npz').exists(), 'Single trial already completed'
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert digest(__file__)==protocol['solver_sha256']
    for path,h in protocol['inputs'].items(): assert digest(ROOT/path)==h,path
    for name,key in [('annotations','annotations'),('contacts','contacts'),('surface_regions','regions')]:
        assert digest(OUT/(name+'.json'))==protocol[key+'_sha256']
    assert (OUT/'controls.json').exists()
    torch.set_num_threads(2);torch.manual_seed(7)
    rig,cam,base,root0=read_inputs();m=Model(rig,cam)
    fixed=torch.tensor(base);root_base=torch.tensor(root0)
    delta=torch.zeros((120,rig.n_bones,3),dtype=torch.float64,requires_grad=True)
    root_delta=torch.zeros((120,3),dtype=torch.float64,requires_grad=True)
    G0,P0,points0,samples0=m.evaluate(fixed,root_base)
    # Only fit split enters tensors/loss. Held-out labels are used after saving.
    rows=[r for r in json.loads((OUT/'annotations.json').read_text())['labels'] if r['split']=='fit']
    fi=torch.tensor([r['frame'] for r in rows]);ji=torch.tensor([m.point_names.index(r['point']) for r in rows])
    target=torch.tensor([r['uv'] for r in rows],dtype=torch.float64)
    sigma=torch.tensor([r['sigma_px'] for r in rows],dtype=torch.float64)
    contact=json.loads((OUT/'contacts.json').read_text());floor=contact['floor_z']
    w=protocol['loss_weights']; history=[];start=time.monotonic()
    opt=torch.optim.Adam([delta,root_delta],lr=protocol['lr'])
    relative_depth0=((P0-P0[:,:1])@m.camR.T)[...,2]
    def loss_terms():
        local=axis_angle_to_matrix(delta)@fixed
        G,P,points,samples=m.evaluate(local,root_base+root_delta)
        residual=(m.project(points)[fi,ji]-target)/sigma[:,None]
        terms={'observation':(torch.sqrt(1+residual.square())-1).mean(),
               'rotation_prior':(local-fixed).square().mean(),
               'depth_prior':((((P-P[:,:1])@m.camR.T)[...,2]-relative_depth0)/.15).square().mean(),
               'root_depth_prior':((root_delta@m.camR.T)[:,2]/.2).square().mean(),
               'position_acceleration':(torch.diff(P,n=2,dim=0)*24**2/10).square().mean(),
               'rotation_acceleration':(torch.diff(G,n=2,dim=0)*24**2/20).square().mean(),
               'floor':(torch.relu(floor-samples[...,2]).topk(max(1,len(m.selected)//20),dim=1).values/.01).square().mean()}
        heights=[];velocity=[]
        for c in contact['intervals']:
            # The lowest moving material vertices define support; bone heads are
            # never pulled to floor. A surface's normal/twist remains uncertain.
            part=samples[c['start']:c['end']+1,m.contact_ids[c['region']]]
            low=part[...,2].min(1).values
            heights.append(((low-floor)/.015).square().mean())
            # Constrain actual point motion (includes rotation), not centroid only.
            v=torch.diff(part,dim=0)[...,:2]*24
            velocity.append((v/.15).square().mean())
        terms['contact_height']=torch.stack(heights).mean()
        terms['contact_velocity']=torch.stack(velocity).mean()
        angles=[]
        for a,b,c in [(1,2,3),(5,6,7),(13,14,15),(19,20,21)]:
            u=torch.nn.functional.normalize(P[:,b]-P[:,a],dim=-1)
            v=torch.nn.functional.normalize(P[:,c]-P[:,b],dim=-1)
            angles.append(torch.relu(-.9063-(u*v).sum(-1)).square().mean())
        terms['joint_bend']=torch.stack(angles).mean()
        return sum(w[k]*v for k,v in terms.items()),terms
    for step in range(protocol['iterations']):
        opt.zero_grad();loss,terms=loss_terms();assert torch.isfinite(loss)
        loss.backward();opt.step()
        if step%50==0 or step==protocol['iterations']-1:
            row=dict(step=step,loss=float(loss.detach()),elapsed_seconds=time.monotonic()-start,
                     **{k:float(v.detach()) for k,v in terms.items()});history.append(row);print(json.dumps(row),flush=True)
    with torch.no_grad():
        local=axis_angle_to_matrix(delta)@fixed
        G,P,points,samples=m.evaluate(local,root_base+root_delta)
    for label,g,p,l,pts in [('baseline',G0,P0,fixed,points0),('candidate',G,P,local,points)]:
        np.savez_compressed(OUT/(label+'.npz'),R=g.numpy(),position=p.numpy(),t=p.numpy()-rig.heads,
                            local=l.numpy(),points=pts.numpy(),fps=24,frame_indices=np.arange(120))
        bvh.write(build_bvh(rig,g.numpy(),p.numpy()-rig.heads,24),OUT/(label+'.bvh'))
    save(OUT/'optimization.json',dict(history=history,seconds=time.monotonic()-start,protocol_sha256=digest(OUT/'protocol.json')))


def review():
    rig,cam,_,_=read_inputs();m=Model(rig,cam)
    rows=json.loads((OUT/'annotations.json').read_text())['labels']
    contacts=json.loads((OUT/'contacts.json').read_text())
    out={}
    predictions={}
    for label in ['baseline','candidate']:
        z=np.load(OUT/(label+'.npz'));P=z['position'];G=z['R']
        predictions[label]=cam.project(z['points'].reshape(-1,3)).reshape(120,-1,2)
        errors=np.array([np.linalg.norm(predictions[label][r['frame'],m.point_names.index(r['point'])]-r['uv']) for r in rows])
        stats={}
        for split in ['fit','heldout']:
            ids=[i for i,r in enumerate(rows) if r['split']==split];e=errors[ids]
            stats[split]=dict(count=len(ids),median_px=float(np.median(e)),mean_px=float(e.mean()),max_px=float(e.max()),
              regions={name:dict(count=sum(rows[i]['point']==name for i in ids),mean_px=float(np.mean([errors[i] for i in ids if rows[i]['point']==name])))
                       for name in sorted(set(rows[i]['point'] for i in ids))})
        coeff=rig.weights[:,:,None]*(rig.verts_arm[:,None,:]-rig.heads[None,:,:])
        verts=np.einsum('tjab,njb->tna',G,coeff)+np.einsum('nj,tja->tna',rig.weights,P)
        dom=rig.weights.argmax(1);cr=[]
        for c in contacts['intervals']:
            bs={'L_palm':[15],'R_palm':[21],'L_foot':[3,4]}[c['region']]
            v=verts[c['start']:c['end']+1][:,np.isin(dom,bs)]
            low=v[...,2].min(1)-contacts['floor_z'];speed=np.linalg.norm(np.diff(v[...,:2],axis=0),axis=-1)*24
            cr.append(dict(**c,height_mean_abs=float(abs(low).mean()),height_max_abs=float(abs(low).max()),
                           material_speed_p95=float(np.percentile(speed,95)),material_speed_max=float(speed.max())))
        lengths=np.linalg.norm(P[:,1:]-P[:,rig.parents[1:]],axis=-1)
        rest_lengths=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
        stats.update(contacts=cr,bone_length_max_error=float(abs(lengths-rest_lengths).max()),
              penetration_max=float(np.maximum(0,contacts['floor_z']-verts[...,2]).max()),
              joint_acceleration_p95=float(np.percentile(np.linalg.norm(np.diff(P,n=2,axis=0),axis=-1)*24**2,95)),
              joint_acceleration_max=float(np.linalg.norm(np.diff(P,n=2,axis=0),axis=-1).max()*24**2),
              last_second_mesh_speed_p95=float(np.percentile(np.linalg.norm(np.diff(verts[-24:],axis=0),axis=-1)*24,95)),
              root_travel=float(np.linalg.norm(P[-1,0]-P[0,0])),
              point_errors=[dict(**r,error_px=float(e)) for r,e in zip(rows,errors)])
        edges=np.unique(np.sort(np.concatenate([rig.faces[:,[0,1]],rig.faces[:,[1,2]],rig.faces[:,[2,0]]]),axis=1),axis=0)
        rest=np.linalg.norm(rig.verts_arm[edges[:,0]]-rig.verts_arm[edges[:,1]],axis=-1)
        stats['deformation']={}
        for name,bs in [('L_arm',[13,14,15]),('R_arm',[19,20,21]),('L_leg',[1,2,3,4]),('R_leg',[5,6,7,8]),('head',[17])]:
            ids=np.isin(dom[edges],bs).all(1)&(rest>rig.diag*1e-5)
            strain=abs(np.linalg.norm(verts[:,edges[ids,0]]-verts[:,edges[ids,1]],axis=-1)/rest[ids]-1)
            stats['deformation'][name]=dict(edge_count=int(ids.sum()),p95_relative_strain=float(np.percentile(strain,95)),max_relative_strain=float(strain.max()))
        np.savez_compressed(OUT/(label+'_mesh.npz'),verts=verts,faces=rig.faces,fps=24,up='Z')
        out[label]=stats
    improvement=1-out['candidate']['heldout']['median_px']/out['baseline']['heldout']['median_px']
    out['heldout_median_improvement_fraction']=improvement
    out['pixel_criterion_met']=bool(improvement>=.2)
    out['status']='needs_review'
    out['limits']='Pixel labels are approximate; four held-out times are not independent 3D truth. Contact timing was checked across the source. Binding unchanged; no engine or challenge-pose qualification.'
    save(OUT/'metrics.json',out)
    print(json.dumps({k:{key:v for key,v in value.items() if key not in ['point_errors','fit','heldout','deformation']} for k,value in out.items() if isinstance(value,dict)},indent=2),flush=True)
    cap=cv2.VideoCapture(str(SOURCE));folder=OUT/'skeleton_frames';folder.mkdir(exist_ok=True)
    # Fixed source camera; no per-frame recentering hides body travel.
    for frame in range(120):
        ok,arr=cap.read();assert ok
        im=Image.fromarray(cv2.cvtColor(arr,cv2.COLOR_BGR2RGB)).resize((640,360))
        canvas=Image.new('RGB',(1280,390),'white')
        for column,label in enumerate(['baseline','candidate']):
            panel=im.copy();d=ImageDraw.Draw(panel)
            uv=predictions[label][frame]/2
            for j,p in enumerate(rig.parents):
                if p>=0:d.line([tuple(uv[p]),tuple(uv[j])],fill=(255,50,70) if label=='baseline' else (20,130,250),width=3)
            for r in rows:
                if r['frame']==frame:
                    x,y=np.array(r['uv'])/2;d.ellipse((x-3,y-3,x+3,y+3),fill='yellow',outline='black')
            canvas.paste(panel,(column*640,30));d=ImageDraw.Draw(canvas)
            d.text((column*640+8,8),f'{label} skeleton | source frame {frame} | {frame/24:.3f}s',fill='black')
        canvas.save(folder/f'{frame:04d}.jpg',quality=90)
    import subprocess
    for label,fps in [('skeleton',24),('skeleton_slow',8)]:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate',str(fps),'-i',str(folder/'%04d.jpg'),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/(label+'.mp4'))],check=True)
    sheet=Image.new('RGB',(1280,390*4),'white')
    for i,f in enumerate([0,45,60,105]):sheet.paste(Image.open(folder/f'{f:04d}.jpg'),(0,390*i))
    sheet.save(OUT/'skeleton_phases.jpg')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','controls','fit','review'])
    globals()[parser.parse_args().stage]()
