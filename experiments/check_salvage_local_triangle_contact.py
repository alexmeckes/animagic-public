"""Analytic fixtures and a saved-character feasibility check before fitting."""
import json
import numpy as np
import torch
from pathlib import Path
from experiments.salvage_local_triangle_contact import penetration_depth
from experiments.salvage_arm_contact_control import Control,OUT as BASE
from experiments.salvage_arm_triangle_repair import OUT as PREVIOUS
from experiments.salvage_walk_posture_fit import vertices
from experiments.salvage_goofy_fall import dump,sha
OUT=BASE.parent/'salvage_arm_local_contact'

def check():
    OUT.mkdir(exist_ok=True)
    torch.set_default_dtype(torch.float64)
    a=torch.tensor([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
    crossing=torch.tensor([[.4,.4,-.5],[.4,.4,.5],[1.,.4,0.]])
    cases={'crossing':crossing,'same_extended_planes_but_separate':crossing+torch.tensor([3.,0.,0.]),
           'parallel_separate':a+torch.tensor([0.,0.,.1]),'coplanar_overlap':a+torch.tensor([.1,.1,0.]),
           'coplanar_separate':a+torch.tensor([3.,0.,0.])}
    results={name:float(penetration_depth(a,b))for name,b in cases.items()}
    assert results['crossing']>0 and results['coplanar_overlap']>0
    assert all(results[n]==0 for n in ['same_extended_planes_but_separate','parallel_separate','coplanar_separate'])
    # A small move along the local negative gradient must lower a genuine overlap.
    moving=crossing.clone().requires_grad_();loss=penetration_depth(a,moving);loss.backward()
    assert torch.isfinite(moving.grad).all() and moving.grad.norm()>0
    decreased=float(penetration_depth(a,moving.detach()-.01*moving.grad))
    assert decreased<results['crossing']
    # Symmetry and a rigid transform must not change the paired geometry result.
    q=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    for b in cases.values():
        assert torch.allclose(penetration_depth(a,b),penetration_depth(b,a),atol=1e-12)
        assert torch.allclose(penetration_depth(a,b),penetration_depth(a@q+2,b@q+2),atol=1e-12)
    c=Control();truth=vertices(c.r,dict(np.load(BASE/'truth.npz')))
    initial=vertices(c.r,dict(np.load(BASE/'initial.npz')))
    rows=json.loads((PREVIOUS/'perturbed_start/0000-audit.json').read_text())['rows'];pairs=set()
    for row in rows:
        if row['frame']%4:continue
        for side in row['sides']:pairs.update((row['frame']//4,a,b)for a,b in side['pairs'])
    x=np.array(sorted(pairs));af=c.r.faces[x[:,1]];bf=c.r.faces[x[:,2]]
    values={}
    for label,V in [('truth',truth),('initial',initial)]:
        aa=torch.tensor(V[x[:,0,None],af]);bb=torch.tensor(V[x[:,0,None],bf])
        d=penetration_depth(aa,bb).numpy()
        values[label]=dict(pairs=len(d),positive=int((d>1e-10).sum()),max=float(d.max()),median=float(np.median(d)))
    assert values['truth']['max']<1e-10,values
    assert values['initial']['positive']>0,values
    dump(OUT/'preflight.json',dict(fixtures=results,gradient_step_depth=decreased,saved_character=values,
      criteria='All analytic assertions pass; previously active constraints must admit known noncrossing truth at depth<=1e-10.',
      hashes={str(p):sha(p)for p in [Path(__file__),Path(__file__).with_name('salvage_local_triangle_contact.py'),BASE/'truth.npz',BASE/'initial.npz',PREVIOUS/'perturbed_start/0000-audit.json']}))
    print(results,values,flush=True)
if __name__=='__main__':check()
