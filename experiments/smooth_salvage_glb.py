"""Preserve loop key poses, replacing linear sampler corners with periodic tangents.

Uses glTF 2.0 Appendix C.5 CUBICSPLINE (in-tangent, value, out-tangent).
This is an isolated export experiment, not a change to the production exporter.
"""
import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from scipy.interpolate import CubicSpline

from animagic import vcache
from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.motion_quality import check_export, evaluate_mesh, sha256
from experiments.preserve_salvage_mesh import read
from experiments.evaluate_skintokens_seams import compare_surface


def patch(source, destination):
    doc,binary=read(source);binary=bytearray(binary);changed=[]
    def access(index):
        a=doc['accessors'][index];v=doc['bufferViews'][a['bufferView']]
        if a['componentType']!=5126 or a.get('sparse') or a.get('normalized'):raise ValueError('Unsupported animation accessor')
        width={'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']]
        return np.ndarray((a['count'],width),dtype='<f4',buffer=binary,
                          offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',width*4),4)).copy()
    for animation in doc['animations']:
        paths={}
        for channel in animation['channels']:
            paths.setdefault(channel['sampler'],set()).add(channel['target']['path'])
        for i,sampler in enumerate(animation['samplers']):
            if sampler.get('interpolation','LINEAR')=='STEP':
                values=access(sampler['output'])
                if not np.allclose(values,values[:1],atol=1e-7,rtol=0):raise ValueError('Moving STEP sampler requires separate review')
                continue
            if sampler.get('interpolation','LINEAR')!='LINEAR':raise ValueError('Only LINEAR inputs supported')
            if len(paths[i])!=1:raise ValueError('Ambiguous shared sampler')
            path=next(iter(paths[i]));times=access(sampler['input']).ravel().astype(float)
            values=access(sampler['output']).astype(float);original=values.copy()
            if len(times)<3 or len(values)!=len(times) or np.any(np.diff(times)<=0):raise ValueError('Invalid loop keys')
            if path=='rotation':
                for k in range(1,len(values)):
                    if np.dot(values[k-1],values[k])<0:values[k]*=-1
            if not np.allclose(values[-1],values[0],atol=2e-6,rtol=0):raise ValueError('Loop endpoints do not close continuously')
            periodic=values.copy();periodic[-1]=periodic[0]
            tangent=CubicSpline(times,periodic,axis=0,bc_type='periodic')(times,1)
            output=np.stack([tangent,values,tangent],axis=1).astype('<f4').reshape(-1,values.shape[1])
            binary.extend(b'\0'*((-len(binary))%4));offset=len(binary);binary.extend(output.tobytes())
            view=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':output.nbytes})
            index=len(doc['accessors']);doc['accessors'].append({'bufferView':view,'componentType':5126,'count':len(output),'type':doc['accessors'][sampler['output']]['type']})
            sampler['output']=index;sampler['interpolation']='CUBICSPLINE'
            changed.append({'sampler':i,'path':path,'keys':len(times),'numeric_key_change':float(np.abs(values-original).max()),
                            'loop_tangent_difference':float(np.abs(tangent[-1]-tangent[0]).max())})
    doc['buffers'][0]['byteLength']=len(binary)
    js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);binary.extend(b'\0'*((-len(binary))%4))
    destination.write_bytes(struct.pack('<III',0x46546c67,2,28+len(js)+len(binary))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(binary),0x004e4942)+binary)
    return changed


def main(source,out):
    out.mkdir(parents=True,exist_ok=True)
    changed=patch(source/'animated.glb',out/'animated.glb')
    for file in ['rig_data.npz','rigged.glb','run.bvh','bake.npz']:shutil.copy2(source/file,out/file)
    rig=load_rig(out/'rig_data.npz')
    q=check_export(Settings(),out/'rig_data.npz',{'glb':str(out/'animated.glb')},out/'quality',
                   frames=85,fps=72,playback='loop',expected=source/'quality/glb_reimport.npz',first_frame=0)
    dense={}
    for fps in [144,288]:
        path=out/f'subframes_{fps}.npz'
        run_script(Settings(),'bake_vertices',input=str(out/'animated.glb'),out=str(path),start=0,end=round(84*fps/72),fps=fps,log_path=out/f'subframes_{fps}.log')
        result=evaluate_mesh(rig,vcache.load(path),playback='loop')
        (out/f'quality_{fps}.json').write_text(json.dumps(result,indent=2)+'\n')
        dense[str(fps)]={'failed_checks':result['failed_checks'],'acceleration':result['checks']['abrupt_acceleration_pct_diag_per_second2']['peak'],
                         'penetration':result['checks']['ground_penetration']['peak']}
    before=vcache.load(source/'quality/glb_reimport.npz')['verts'];after=vcache.load(out/'quality/glb_reimport.npz')['verts']
    report={'status':q['status'],'source_sha256':sha256(source/'animated.glb'),'samplers':changed,
            'surface_preservation':compare_surface(source/'animated.glb',out/'animated.glb'),
            'key_pose_max_error_pct_diag':float(np.linalg.norm(before-after,axis=-1).max()/rig.diag*100),
            'dense':dense,'scope':'Key poses, duration, rig and skin preserved; interpolation between poses changed.',
            'specification':'https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#interpolation-cubic'}
    (out/'interpolation_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samplers'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();main(args.source,args.out)
