"""Direct Stage-0 reconstruction of fixed hop frames, with exact opening control."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

CASE=Path('/tmp/animagic_turn_hop_direct_shapes')
ROOT=Path('/workspace/animagic_actionmesh')
sys.path.insert(0,str(ROOT/'source/third_party/TripoSG'))
record=dict(status='importing',started=time.time(),stage0_calls=0,stage1_calls=0,stage2_calls=0,frames=[])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save():
    tmp=CASE/'run-record.tmp.json'
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(CASE/'run-record.json')


assert not (CASE/'run-record.json').exists(),'Reconcile instead of repeating inference'
save()
try:
    import inspect
    import subprocess
    import numpy as np
    import torch
    from PIL import Image
    from actionmesh.external.triposg import TripoSGPipelinePlus
    from actionmesh.preprocessing.mesh_processor import MeshPostprocessor
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    def th(t):
        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    pr=json.loads((CASE/'protocol.json').read_text())
    assert sha(Path(__file__))==pr['worker_sha256']
    for name,digest in pr['input_hashes'].items():
        assert sha(CASE/name)==digest,name
    for name,digest in pr['upstream_hashes'].items():
        assert sha(ROOT/'source'/name)==digest,name
    assert subprocess.check_output(['git','-C',str(ROOT/'source/third_party/TripoSG'),'rev-parse','HEAD'],text=True).strip()==pr['triposg_commit']
    upstream=CASE/'upstream'
    upstream.mkdir()
    for name in pr['upstream_hashes']:
        dest=upstream/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/'source'/name).read_bytes())
    record.update(status='loading_single_image_model',imports_seconds=time.time()-record['started'],
                  gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
    save()
    pipe=TripoSGPipelinePlus.from_pretrained(str(ROOT/'source/pretrained_weights/TripoSG'),
        local_files_only=True).to(torch.float16).to('cuda')
    cp=torch.load(CASE/'checkpoint/motion-latents.pt',map_location='cpu',weights_only=True)
    anchor=np.load(CASE/'checkpoint/anchor-native.npz')
    folder=CASE/'independent'
    folder.mkdir()
    (CASE/'latents').mkdir()
    # Invoke the inherited implementation directly solely to retain raw extraction
    # arrays. The callback is the same clone performed by TripoSGPipelinePlus.
    for i in pr['frames']:
        record.update(status=f'direct_frame_{i:02d}')
        save()
        t0=time.time()
        captured={}

        def capture(_pipe,_step,_time,kwargs):
            captured['latents']=kwargs['latents'].clone()
            return kwargs

        with torch.inference_mode():
            raw,meshes=TripoSGPipeline.__call__(pipe,
                image=Image.open(CASE/f'conditioned/{i:04d}.png').convert('RGB'),
                num_inference_steps=100,num_tokens=2048,guidance_scale=7.5,
                generator=torch.Generator(device='cuda').manual_seed(44),
                callback_on_step_end=capture,callback_on_step_end_tensor_inputs=['latents'],
                bounds=(-1.005,-1.005,-1.005,1.005,1.005,1.005),
                dense_octree_depth=8,hierarchical_octree_depth=9,flash_octree_depth=9,
                use_flash_decoder=True,return_dict=False)
        record['stage0_calls']+=1
        latent=captured['latents'].detach().cpu()
        torch.save(latent,CASE/f'latents/{i:04d}.pt')
        v,f=np.asarray(raw[0][0],dtype=np.float32),np.asarray(raw[0][1],dtype=np.int32)
        assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
        out=v[:,[2,0,1]].copy()
        out[:,0]*=-1
        path=folder/f'{i:04d}.npz'
        np.savez_compressed(path,vertices=out,faces=f)
        if i==0:
            processed=MeshPostprocessor(face_decimation=40000,floaters_threshold=.02).process_mesh(meshes[0],seed=44)
            expected=np.load(CASE/'checkpoint/opening-independent.npz')
            control=dict(latent_exact=th(latent[0])==th(cp['items'][0]),
                raw_vertices_exact=bool(np.array_equal(out,expected['vertices'])),
                raw_faces_exact=bool(np.array_equal(f,expected['faces'])),
                processed_vertices_exact=bool(np.array_equal(processed.vertices,anchor['vertices'])),
                processed_faces_exact=bool(np.array_equal(processed.faces,anchor['faces'])))
            control['passed']=all(control.values())
            (CASE/'opening-control.json').write_text(json.dumps(control,indent=2)+'\n')
            assert control['passed'],'Opening Stage0 reconstruction mismatch; stop before interpreting challenge poses'
        record['frames'].append(dict(frame=i,source_seconds=i/6,seconds=time.time()-t0,
            latent_sha256=th(latent),vertices=len(v),faces=len(f),sha256=sha(path)))
        save()
    record.update(status='completed_needs_visual_review',elapsed_seconds=time.time()-record['started'],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    save()
    files=[p for p in CASE.rglob('*') if p.is_file() and p.name not in ['protocol.json','manifest.json']
        and p.relative_to(CASE).parts[0] not in ['checkpoint','conditioned']]
    (CASE/'manifest.json').write_text(json.dumps({str(p.relative_to(CASE)):sha(p) for p in files},indent=2)+'\n')
except Exception as exc:
    (CASE/'failure-traceback.txt').write_text(traceback.format_exc())
    record.update(status='failed',error_type=type(exc).__name__,error=str(exc))
    save()
    raise
