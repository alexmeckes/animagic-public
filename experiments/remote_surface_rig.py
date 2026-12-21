"""One saved SkinTokens prediction, then shared surface-aware postprocessing."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True)
    args=parser.parse_args();out=Path(args.directory);source=out/'input.glb'
    sys.path.insert(0,str(out));sys.path.insert(0,'/workspace/SkinTokens')
    import demo
    from surface import infer_attachments,surface_weights
    original=demo.post_bpy_payload
    generation=dict(top_k=5,top_p=.95,temperature=1.,repetition_penalty=2.,num_beams=10)
    torch.manual_seed(20260910);np.random.seed(20260910)
    def export(asset):
        raw={k:np.asarray(getattr(asset,k)) for k in ['vertices','faces','joints','parents','skin']}
        np.savez_compressed(out/'prediction_raw.npz',**raw)
        objects=[]
        for i,name in enumerate(asset.mesh_names):
            s=asset.get_vertex_slice(i);objects.append({'name':str(name),'v_offset':int(s.start),'v_count':int(s.stop-s.start)})
        attachments=infer_attachments(asset.vertices,asset.faces,objects,bind_weights=asset.skin)
        vertices,faces,weights=surface_weights(asset.vertices,asset.faces,asset.skin,attachments)
        voxel=asset.voxel(resolution=196)
        weights *= demo.voxel_skin(grid=0,grid_coords=voxel.coords,joints=asset.joints,
                                   vertices=vertices,faces=faces,mode='square',voxel_size=voxel.voxel_size)
        weights /= weights.sum(1,keepdims=True)
        candidate=copy.deepcopy(asset);candidate.skin=weights[attachments['mapping']]
        np.savez_compressed(out/'prediction_surface.npz',**{**raw,'skin':candidate.skin})
        np.savez_compressed(out/'surface.npz',vertices=vertices,faces=faces,mapping=attachments['mapping'])
        for name,value in [('raw',asset),('surface',candidate)]:
            if original('transfer',dict(source_asset=copy.deepcopy(value),target_path=str(source),
                                       export_path=str(out/f'{name}.glb'),group_per_vertex=4))!='ok':
                raise RuntimeError('Export failed: '+name)
        result={'complete':True,'prediction_count':1,'seed':20260910,'generation':generation,
                'surface':attachments['report'],'objects':objects,
                'upstream_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'upstream_status':subprocess.check_output(['git','status','--porcelain'],text=True).strip()}
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    saved=out/'raw_prediction.pt'
    if saved.exists():
        export(torch.load(saved,map_location='cpu',weights_only=False))
        return
    marker=out/'prediction_started.json'
    if marker.exists():
        raise RuntimeError('Prediction already started without saved output; do not silently resample')
    marker.write_text(json.dumps({'seed':20260910})+'\n')
    def capture(endpoint,payload):
        if endpoint!='export' or 'asset' not in payload:
            raise RuntimeError('Unexpected prediction export contract')
        torch.save(payload['asset'],saved);export(payload['asset']);return 'ok'
    demo.post_bpy_payload=capture
    demo.run_rig([source],use_skeleton=False,use_transfer=False,use_postprocess=False,
                 output_paths=[out/'unused.glb'],model_ckpt=str(demo.MODEL_CKPTS[0]),hf_path=None,**generation)


if __name__=='__main__':main()
