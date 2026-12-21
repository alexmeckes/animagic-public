"""Extract paired exports and plot predicted joints before semantic retargeting."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig

OUT=Path('experiments/out/salvage_skintokens')

def main():
    for name in ['raw_transfer','raw_native','post_transfer','post_native']:
        folder=OUT/name;folder.mkdir(exist_ok=True)
        if not (folder/'rig_data.npz').exists():
            run_script(Settings(),'export_rig_data',input=str(OUT/(name+'.glb')),out=str(folder/'rig_data.npz'),log_path=folder/'extract.log')
    rig=load_rig(OUT/'raw_transfer/rig_data.npz')
    fig,axs=plt.subplots(1,2,figsize=(16,9))
    for ax,axes,title in zip(axs,[(0,2),(1,2)],['Front: X / Z','Side: Y / Z']):
        v=rig.verts_world;h=rig.arm_to_world(rig.heads)
        ax.scatter(v[:,axes[0]],v[:,axes[1]],s=.15,c='lightgray')
        for i,p in enumerate(rig.parents):
            if p>=0:ax.plot(h[[p,i],axes[0]],h[[p,i],axes[1]],c='teal',lw=1)
            ax.scatter(h[i,axes[0]],h[i,axes[1]],s=10,c='red')
            ax.annotate(rig.bone_names[i].removeprefix('bone_'),h[i,list(axes)],fontsize=7)
        ax.set_aspect('equal');ax.set_title(title)
    fig.tight_layout();fig.savefig(OUT/'predicted_skeleton.png',dpi=140);plt.close(fig)
    report={'arm_world':rig.arm_world.tolist(),'vertices':len(rig.verts_world),'faces':len(rig.faces),
            'bones':[{'name':n,'parent':rig.bone_names[p] if p>=0 else None,'head':h.tolist(),'tail':t.tolist()} for n,p,h,t in zip(rig.bone_names,rig.parents,rig.heads,rig.tails)]}
    (OUT/'skeleton.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
