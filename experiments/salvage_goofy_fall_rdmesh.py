"""One R-DMesh GPU reconstruction of the saved goofy fall; isolate the prior run."""
import argparse
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np
from scipy.spatial import cKDTree

from animagic import vcache
from animagic.backends.runpod_backend import RunPodBackend
from animagic.blender_runner import run_script
from animagic.media import resample_to_frames
from animagic.pipeline import run_concept
from animagic.rig import load_rig
from animagic.stages.recon import ReconOutput
from animagic.workspace import Workspace
from experiments.salvage_goofy_fall import OUT as BASELINE, CHAR, NAME, CONCEPT, POD, SavedVideo, settings as base_settings, sha, dump

OUT=Path('experiments/out/salvage_goofy_fall_rdmesh')
NEUTRAL=CHAR/'rig/rigged.glb'
VIDEO=BASELINE/'reference.mp4'


def settings():
    return base_settings().model_copy(update={'runs_dir':OUT/'runs','motion_source':'rdmesh','preview':False})


def prepare(s):
    OUT.mkdir(parents=True,exist_ok=True)
    review=json.loads((BASELINE/'source_review.json').read_text())
    assert review['decision']=='accepted' and review['video_sha256']==sha(VIDEO)
    paths=[VIDEO,BASELINE/'source_review.json',NEUTRAL,CHAR/'rig/rig_data.npz',
        CHAR/'rig/turnaround/cameras.json',Path(__file__),Path('animagic/pipeline.py'),
        Path('animagic/stages/recon.py'),Path('animagic/stages/fit.py'),Path('animagic/backends/runpod_backend.py')]
    protocol={'hypothesis':'Full 3D surface motion from R-DMesh improves the fall/support and far arm relative to the frozen tracking-based attempt.',
        'path':'GPU R-DMesh -> cached raw surface -> rest anchoring -> skeletal fit -> routing/export/review',
        'rig':'Reused conditioned SkinTokens 22-joint rig and frozen fit4 weights; no new rigging or compression.',
        'source':'Same accepted five-second goofy fall; no new video generation.',
        'comparison_baseline':str(BASELINE),'seed':20260911,'new_CoTracker':False,'new_SkinTokens':False,'ReCamMaster':False,
        'settings':s.model_dump(mode='json',exclude={'fal_key','minimax_api_key','runpod_api_key','hf_token'}),
        'hashes':{str(p):sha(p) for p in paths},
        'budget':'One neural motion prediction on existing pod only; GPU section bounded to 35 minutes, then shut down before local fitting. No automatic installs or weight downloads.',
        'limits':'R-DMesh is an inferred 3D prior, not independent ground truth. Rig remains unqualified. Raw motion and skeletal fit reviewed separately; morph-cache success does not qualify a shared skeleton.',
        'mapping':'Verify neutral geometry correspondence and equivalence of coincident raw trajectories before shared nearest-rest mapping.'}
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:dump(OUT/'protocol.json',protocol)
    # An isolated manifest references the identical prepared rig; baseline files are untouched.
    target=Workspace(s).char_manifest(NAME).path
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(CHAR/'character.json',target)
    resample_to_frames(s,VIDEO,OUT/'input_64.mp4',64)
    print('Frozen source/rig; independent output workspace prepared',flush=True)


class ExistingPod(RunPodBackend):
    def create(self,*args,**kwargs):raise RuntimeError('Existing pod only')
    def ensure_setup(self,*args,**kwargs):raise RuntimeError('Environment incomplete; no automatic rebuild')


def gpu(s):
    target=OUT/'recon/rdmesh.glb'
    if target.exists() and (OUT/'gpu_complete.json').exists():
        assert sha(target)==json.loads((OUT/'gpu_complete.json').read_text())['sha256'];print('Saved GPU output reused');return
    if (OUT/'gpu_jobs.json').exists():raise RuntimeError('Prior GPU jobs exist; recover their result before any resubmission')
    protocol=json.loads((OUT/'protocol.json').read_text())
    for p,h in protocol['hashes'].items():assert sha(p)==h,p
    backend=ExistingPod(s);pod=backend.find_pod();assert pod and pod['id']==POD
    started=time.monotonic();jobs=[]
    def timeout(*args):raise TimeoutError('35-minute GPU budget reached')
    old=signal.signal(signal.SIGALRM,timeout);signal.alarm(2100)
    try:
        backend.up(wait_setup=False);c=backend.client(ensure_setup=False)
        health=c.health();dump(OUT/'gpu_health.json',health)
        assert health['markers'].get('.setup_done') and health['markers'].get('weights_complete'),'Installed R-DMesh weights/environment required'
        checkpoint=OUT/'dependencies/u2net.onnx'
        assert sha(checkpoint)=='8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491'
        if not c.exists('/workspace/weights/rembg/u2net.onnx'):
            print('Uploading verified background-removal checkpoint',flush=True)
            dump(OUT/'dependency_upload.json',c.put(checkpoint,'/workspace/weights/rembg/u2net.onnx'))
        audit=c.exec("cd /workspace/R-DMesh && git rev-parse HEAD && sha256sum test_drive.py utils/render_texture.py && md5sum /workspace/weights/rembg/u2net.onnx",timeout=30)
        dump(OUT/'remote_source_audit.json',audit);assert audit['rc']==0 and '60024c5c889badc19c04ad937298a77b' in audit['stdout'],'Source/segmentation checkpoint preflight failed'
        raw_job=c.job;raw_wait=c.wait_job
        def saved_job(command,*args,**kwargs):
            jid=raw_job(command,*args,**kwargs);jobs.append({'id':jid,'command':command});dump(OUT/'gpu_jobs.json',jobs);return jid
        def bounded_wait(jid,*args,**kwargs):
            kwargs['timeout']=min(kwargs.get('timeout',1800),1800);kwargs['log']=lambda msg:print(msg,flush=True)
            return raw_wait(jid,*args,**kwargs)
        c.job=saved_job;c.wait_job=bounded_wait
        result=backend.recon(OUT/'input_64.mp4',NEUTRAL,OUT/'recon',seed=20260911,n_frames=64,
            duration=5.,concept=CONCEPT,rig_data=CHAR/'rig/rig_data.npz',log_dir=OUT/'logs')
        dump(OUT/'gpu_complete.json',{'path':str(result.path),'sha256':sha(result.path),'meta':result.meta,'kind':result.kind})
        print('GPU reconstruction saved',result.path,flush=True)
    except BaseException as exc:
        dump(OUT/'gpu_failure.json',{'type':type(exc).__name__,'message':str(exc)});raise
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,old)
        if backend._client:
            for job in jobs:
                try:dump(OUT/(job['id']+'_final.json'),backend._client.job_status(job['id'],tail=100000))
                except Exception:pass
        backend.stop();pod=backend.find_pod()
        dump(OUT/'pod_final.json',{'id':pod['id'] if pod else None,'status':pod.get('desiredStatus') if pod else None,'elapsed_seconds':time.monotonic()-started})
        print('GPU stopped',flush=True)


def audit_cache(s):
    raw_path=OUT/'raw_cache.npz'
    if not raw_path.exists():run_script(s,'morph_glb_to_cache',input=str(OUT/'recon/rdmesh.glb'),out=str(raw_path),fps=1.,log_path=OUT/'logs/raw_cache.log')
    raw=vcache.load(raw_path);rig=load_rig(CHAR/'rig/rig_data.npz');basis=vcache.to_zup(raw['basis'],raw['up']);verts=vcache.to_zup(raw['verts'],raw['up'])
    # Nearest-rest transfer is safe for seam ties only if their entire motions agree.
    tol=rig.diag*1e-5;tree=cKDTree(basis);dist,idx=tree.query(rig.verts_world)
    if dist.max()>tol:raise RuntimeError('Raw neutral geometry does not match the frozen rig; retain raw output for diagnosis')
    peak=0.;groups=0
    for ids in tree.query_ball_point(rig.verts_world,tol):
        if len(ids)>1:
            groups+=1;peak=max(peak,float(np.linalg.norm(verts[:,ids]-verts[:,ids[:1]],axis=-1).max()))
    if peak>tol:raise RuntimeError('Coincident raw vertices have different motion; exact corner transfer is required')
    tri_src=np.sort(cKDTree(rig.verts_world).query(basis)[1][raw['faces']],axis=1)
    # Compare faces by rest-position signatures; seam row identities may differ.
    def signatures(v,f):
        quant=np.rint(v/tol).astype(np.int64)
        return sorted(tuple(sorted(tuple(quant[i]) for i in face)) for face in f)
    # Floating rounding can straddle a grid cell; nearest rest coordinates remove it.
    snapped=rig.verts_world[cKDTree(rig.verts_world).query(basis)[1]]
    assert signatures(snapped,raw['faces'])==signatures(rig.verts_world,rig.faces),'Raw triangle coverage changed'
    dump(OUT/'correspondence_audit.json',{'max_neutral_error':float(dist.max()),'tolerance':tol,'coincident_groups_checked':groups,
        'peak_coincident_motion_difference':peak,'triangles_preserved':True,'raw_vertices':len(basis),'rig_vertices':len(rig.verts_world),
        'raw_sha256':sha(raw_path),'mapping':'Nearest neutral vertex; all in-tolerance tie trajectories verified equivalent across the complete clip.'})
    np.save(OUT/'rig_to_raw_rows.npy',idx)


class SavedReconstruction:
    name='runpod:rdmesh:saved'
    def recon(self,*args,**kwargs):
        d=json.loads((OUT/'gpu_complete.json').read_text());assert sha(d['path'])==d['sha256']
        return ReconOutput(d['kind'],Path(d['path']),{**d['meta'],'reused_saved_gpu_result':True})


def local(s):
    audit_cache(s)
    result=run_concept(s,NAME,CONCEPT,backend=SavedReconstruction(),provider=SavedVideo(),
        view='side_high',seed=20260911,playback='one-shot',motion='rdmesh')
    dump(OUT/'result.json',result);print('Local pipeline complete',result['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['prepare','gpu','local','all']);a=p.parse_args();s=settings()
    if a.stage=='all':prepare(s);gpu(s);local(s)
    else:globals()[a.stage](s)
