"""Saved-asset RPC smoke test for the lazy Blender service; no inference."""
import argparse
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch
from animagic.backends.runpod_backend import RunPodBackend
from animagic.config import Settings
from animagic.stages.motion_quality import sha256

OUT = Path('experiments/out/skintokens_startup_smoke')
REMOTE = '/workspace/animagic/startup_smoke'
SCRIPT = Path('animagic/remote/skintokens_bpy_start.py')
SOURCE = Path('experiments/out/salvage_direct_run/heat_islands/rigged.glb')


def main(upstream, out=OUT):
    # Deserialization uses the same inspected Asset class as the trusted pod.
    upstream = Path(upstream).resolve()
    from animagic.remote.skintokens_bpy_start import lazy_spec, fixed_parser
    lazy_spec((upstream/'src/server/spec.py').read_bytes())
    fixed_parser((upstream/'src/rig_package/parser/bpy.py').read_bytes())
    sys.path.insert(0,str(upstream))
    from src.rig_package.info.asset import Asset
    OUT = Path(out)
    OUT.mkdir(parents=True,exist_ok=True)
    receipt = OUT/'attempt.json'
    if receipt.exists(): raise RuntimeError('Inspect the existing smoke-test receipt before retrying')
    b = RunPodBackend(Settings(runpod_auto_start=False)); p = b.find_pod()
    if p is None or p.get('desiredStatus') != 'EXITED': raise RuntimeError('Existing stopped pod required')
    report = {'status':'started','new_predictions':0,'script_sha256':sha256(SCRIPT),
              'harness_sha256':sha256(__file__),'source_sha256':sha256(SOURCE),'pod_id':p['id']}
    (OUT/'executed_start.py').write_bytes(SCRIPT.read_bytes())
    (OUT/'executed_smoke.py').write_bytes(Path(__file__).read_bytes())
    receipt.write_text(json.dumps(report,indent=2)+'\n')
    c = None; jid = None; started = time.monotonic()
    try:
        b.up(wait_setup=False,log=lambda s:print(s,flush=True)); c = b.client(ensure_setup=False)
        c.put(SCRIPT,REMOTE+'/start.py'); c.put(SOURCE,REMOTE+'/input.glb')
        jid = c.job(f'python3 {REMOTE}/start.py --timeout 900 --receipt {REMOTE}/startup.json')
        c.wait_job(jid,timeout=990,log=lambda s:print(s,flush=True),label='Blender RPC smoke startup')

        def rpc(endpoint,payload,tag,method):
            path = OUT/(tag+'_request.pt'); torch.save(payload,path)
            c.put(path,REMOTE+'/'+path.name)
            if method == 'POST':
                # Match upstream demo.post_bpy_payload: send a small file
                # pointer, not a multi-megabyte Asset in the HTTP request body.
                pointer = OUT/(tag+'_pointer.pt')
                torch.save({'payload_path':REMOTE+'/'+path.name},pointer)
                c.put(pointer,REMOTE+'/'+pointer.name); path = pointer
            cmd = f'curl --fail --silent --show-error --max-time 120 -H "Content-Type: application/octet-stream" -X {method} --data-binary @{shlex.quote(REMOTE+"/"+path.name)} http://localhost:59876/{endpoint} -o {shlex.quote(REMOTE+"/"+tag+"_response.pt")}'
            result = c.exec(cmd,timeout=130)
            (OUT/(tag+'_transport.json')).write_text(json.dumps(result,indent=2)+'\n')
            if result['rc'] != 0: raise RuntimeError(f'{endpoint} request failed: '+result['stdout']+result.get('stderr',''))
            local = OUT/(tag+'_response.pt'); c.get(REMOTE+'/'+local.name,local)
            answer = torch.load(local,map_location='cpu',weights_only=False)
            if isinstance(answer,dict) and 'error' in answer: raise RuntimeError(str(answer))
            return answer

        original = rpc('load',REMOTE+'/input.glb','load','GET')
        if not isinstance(original,Asset) or original.J != 23 or original.F != 9862:
            raise RuntimeError('Saved source load returned unexpected topology/skeleton')
        exported = rpc('export',{'asset':original,'filepath':REMOTE+'/roundtrip.glb'},'export','POST')
        if exported != 'ok': raise RuntimeError('Native export failed')
        c.get(REMOTE+'/roundtrip.glb',OUT/'roundtrip.glb')
        report['native_export_succeeded'] = True
        again = rpc('load',REMOTE+'/roundtrip.glb','reload','GET')
        if not isinstance(again,Asset) or again.F != original.F or again.J != original.J:
            raise RuntimeError('Roundtrip changed triangle or joint counts')
        if set(again.joint_names) != set(original.joint_names): raise RuntimeError('Roundtrip changed joint names')
        ids = [again.joint_names.index(n) for n in original.joint_names]
        error = np.linalg.norm(original.joints-again.joints[ids],axis=1).max()
        if error > 1e-5: raise RuntimeError('Roundtrip changed joint positions')
        def parent_names(asset):
            return {n:None if p<0 else asset.joint_names[p] for n,p in zip(asset.joint_names,asset.parents)}
        if parent_names(original) != parent_names(again): raise RuntimeError('Roundtrip changed parent hierarchy')
        if not np.isfinite(again.vertices).all() or not np.isfinite(again.skin).all(): raise RuntimeError('Nonfinite roundtrip')
        # Exercise the existing-object branch that previously failed in transfer.
        # This is direct rebinding to the same source, not nearest-neighbor transfer.
        retained = rpc('load',REMOTE+'/input.glb','retained_load','GET')
        result = rpc('export',{'asset':retained,'filepath':REMOTE+'/retained.glb','use_origin':True},'retained_export','POST')
        if result != 'ok': raise RuntimeError('Retained export failed')
        c.get(REMOTE+'/retained.glb',OUT/'retained.glb')
        report['retained_export_succeeded'] = True
        retained_again = rpc('load',REMOTE+'/retained.glb','retained_reload','GET')
        if retained_again.J!=original.J or retained_again.F!=original.F or parent_names(retained_again)!=parent_names(original):
            raise RuntimeError('Retained export changed topology/skeleton')
        # Exact triangle/corner mapping handles export seam splits without a
        # nearest-position guess. Check neutral geometry and dense skin values.
        from experiments.conditioned_binding_audit import corner_rows
        checks={}
        for name,loaded in [('native',again),('retained',retained_again)]:
            diag=float(np.linalg.norm(np.ptp(original.vertices,axis=0)))
            rows,geometry=corner_rows(original.vertices,original.faces,loaded.vertices,loaded.faces,diag*1e-6)
            columns=[original.joint_names.index(n) for n in loaded.joint_names]
            delta=float(np.abs(original.skin[rows][:,columns]-loaded.skin).max())
            joint_delta=float(np.linalg.norm(original.joints[columns]-loaded.joints,axis=1).max())
            checks[name]={'geometry':geometry,'weight_max_abs_error':delta,'joint_position_peak':joint_delta}
            report['roundtrip_checks']=checks
            if delta>1e-5 or joint_delta>1e-5: raise RuntimeError(f'{name} changed binding or joints: {checks[name]}')
        report.update(status='passed',loaded_vertices=original.N,exported_vertices=again.N,
            triangles=again.F,joints=again.J,joint_position_peak=float(error),parent_hierarchy_preserved=True,
            roundtrip_sha256=sha256(OUT/'roundtrip.glb'),
            retained_sha256=sha256(OUT/'retained.glb'),
            scope='Real native and use_origin load/export/reload with torch Asset serialization. Checks geometry/corner correspondence, dense weights, joint positions/names/parents and finite arrays. No nearest-neighbor transfer, deformation, checkpoint or inference certification.')
        print('Saved character load/export/reload RPC smoke passed.',flush=True)
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if c is not None and jid is not None:
                (OUT/'job.json').write_text(json.dumps(c.job_status(jid,tail=200000),indent=2)+'\n')
                if c.exists(REMOTE+'/startup.json'):
                    c.get(REMOTE+'/startup.json',OUT/'service.json')
                    service = json.loads((OUT/'service.json').read_text())
                    if service.get('log'): c.get(service['log'],OUT/'imports.log')
        finally:
            b.stop(); final = b.find_pod()
            report.update(seconds=time.monotonic()-started,pod_final_status=final.get('desiredStatus') if final else None)
            receipt.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=OUT)
    main(**vars(parser.parse_args()))
