"""Locate local tail/hind-foot strain across the ActionMesh window handoff.

Uses fixed first-pose surface regions; no joint or source-3D accuracy claim.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[1]
CASES={name:ROOT/f'experiments/out/dog_actionmesh_hurdle_{name}' for name in ['centered','foreground']}
OUT=CASES['foreground']/'rear-audit'

def measure(folder):
    vp=folder/'output/deformations_vertices.npy';fp=folder/'output/deformations_faces.npy'
    v=np.load(vp);f=np.load(fp);r=v[0];lo=r.min(0);hi=r.max(0);extent=hi-lo;mid=(lo+hi)/2
    masks=dict(tail_upper_rear=(r[:,1]>lo[1]+.8*extent[1])&(r[:,2]>lo[2]+.65*extent[2]),
               hind_low_positive_x=(r[:,1]>mid[1])&(r[:,2]<lo[2]+.2*extent[2])&(r[:,0]>mid[0]),
               hind_low_negative_x=(r[:,1]>mid[1])&(r[:,2]<lo[2]+.2*extent[2])&(r[:,0]<mid[0]))
    edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    lengths=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)
    areas=np.linalg.norm(np.cross(v[:,f[:,1]]-v[:,f[:,0]],v[:,f[:,2]]-v[:,f[:,0]]),axis=-1)/2
    regions={}
    for name,mask in masks.items():
        e=mask[edges].all(1)&(lengths[0]>1e-7);t=mask[f].all(1)&(areas[0]>1e-10)
        assert e.sum()>20 and t.sum()>20
        ratio=lengths[:,e]/lengths[0,e];area_ratio=areas[:,t]/areas[0,t]
        records=[dict(frame=i,time=i/6,edge_log_strain_p95=float(np.percentile(abs(np.log(np.maximum(ratio[i],1e-8))),95)),
                      edge_ratio_p05=float(np.percentile(ratio[i],5)),edge_ratio_p95=float(np.percentile(ratio[i],95)),
                      fraction_triangles_below_tenth_rest_area=float(np.mean(area_ratio[i]<.1))) for i in range(31)]
        regions[name]=dict(vertices=int(mask.sum()),edges=int(e.sum()),triangles=int(t.sum()),frames=records,
                           first_window_max=max(r['edge_log_strain_p95'] for r in records[:16]),
                           second_window_max=max(r['edge_log_strain_p95'] for r in records[16:]))
    np.savez(OUT/f'{folder.name}-regions.npz',**masks)
    return dict(regions=regions,bounds=[lo.tolist(),hi.tolist()],hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [vp,fp]})

def main():
    OUT.mkdir(exist_ok=True)
    result=dict(cases={k:measure(p) for k,p in CASES.items()},
                selector='Own first-pose bbox fractions: upper-rear tail Y>80%,Z>65%; hind low Y>50%,Z<20%,split atX50%. Fixed vertices across time.',
                scope='Descriptors corroborate local deformation; no anatomical joint or calibrated source3D measurement. Different topology and anchor shapes across cases.',
                temporal_context='Saved upstream config:16-frame context,slide15. Second decoded window uses mesh atframe15 as anchor; first new output isframe16.',
                causal_limit='Timing correlation alone does not distinguish latent motion errors from mesh decoder/anchor propagation.')
    (OUT/'regional-strain.json').write_text(json.dumps(result,indent=2)+'\n')
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
    ids=[14,15,16,17,20,30];sheet=Image.new('RGB',(1350,340*len(ids)),'#eaf0f7');draw=ImageDraw.Draw(sheet)
    for row,i in enumerate(ids):
        inp=Image.open(CASES['foreground']/'input'/f'{i:04}.png').convert('RGBA');panel=Image.new('RGBA',inp.size,'#dce3eb');panel.alpha_composite(inp)
        panels=[panel.convert('RGB').crop((300,0,628,488))]
        panels += [Image.open(CASES[name]/'render-x'/f'{i:04}.png').crop((340,40,720,560)) for name in ['centered','foreground']]
        for k,(im,label) in enumerate(zip(panels,['Source rear','Earlier recovery','Tighter crop'])):
            tile=ImageOps.contain(im,(440,300));sheet.paste(tile,(k*450+(450-tile.width)//2,row*340+35))
            draw.text((k*450+8,row*340+5),f'{label}: {i/6:.3f}s',font=font,fill='black')
    sheet.save(OUT/'rear-sequence.jpg',quality=95)
    for case,data in result['cases'].items():
        print(case)
        for name,r in data['regions'].items():
            print(name,'edge log-strain p95:',[(i,round(r['frames'][i]['edge_log_strain_p95'],3)) for i in [14,15,16,17,30]])

if __name__=='__main__':main()
