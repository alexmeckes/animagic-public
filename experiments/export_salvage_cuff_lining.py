"""Export and qualify the added inner cuffs; map old surfaces explicitly."""
from pathlib import Path
import json
import shutil
import struct
import numpy as np
from scipy.spatial import cKDTree

from animagic import bvh,vcache
from animagic.config import Settings
from animagic.blender_runner import run_script
from animagic.rig import load_rig
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic.stages.motion_quality import check_export,evaluate_mesh,sha256
from experiments.preserve_salvage_mesh import preserve
from experiments.repair_salvage_skin import strain_report

BASE=Path('experiments/out/salvage_run_pilot/binding_repair');OUT=BASE/'cuff_lined';SOURCE=BASE/'cuff_coupled'


def restore_original_weights(path, current, original):
    # Blender drops tiny weights on export. Restore those on matching original
    # surface vertices, including new UV/material copies at the hem.
    tree=cKDTree(np.c_[original.verts_world/original.diag,original.weights])
    distance,nearest=tree.query(np.c_[current.verts_world/original.diag,current.weights])
    matched=distance<.001
    if np.max(np.linalg.norm(current.verts_world[matched]-original.verts_world[nearest[matched]],axis=1))>1e-5:
        raise ValueError('Ambiguous original-surface mapping')
    weights=current.weights.copy();weights[matched]=original.weights[nearest[matched]]
    data=bytearray(path.read_bytes());n,kind=struct.unpack_from('<II',data,12);doc=json.loads(data[20:20+n]);start=20+n+8
    columns=[current.bone_names.index(doc['nodes'][i]['name']) for i in doc['skins'][0]['joints']]
    def access(index):
        a=doc['accessors'][index];v=doc['bufferViews'][a['bufferView']];dtype={5126:'<f4',5123:'<u2',5121:'u1'}[a['componentType']];item=np.dtype(dtype).itemsize
        if a['type']!='VEC4':raise ValueError('Expected skin VEC4')
        return np.ndarray((a['count'],4),dtype=dtype,buffer=data,offset=start+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',item*4),item))
    offset=0
    for primitive in doc['meshes'][0]['primitives']:
        joints=access(primitive['attributes']['JOINTS_0']);values=access(primitive['attributes']['WEIGHTS_0']);count=len(joints)
        existing=np.zeros((count,current.n_bones));np.add.at(existing,(np.arange(count)[:,None],np.asarray(columns)[joints]),values)
        if not np.allclose(existing,current.weights[offset:offset+count],atol=2e-7,rtol=0):raise ValueError('Primitive rows do not match extracted skin')
        target=weights[offset:offset+count,columns];selected=np.argsort(-target,axis=1)[:,:4];joints[:]=selected;values[:]=np.take_along_axis(target,selected,axis=1);offset+=count
    if offset!=len(current.weights):raise ValueError('Vertex count mismatch')
    path.write_bytes(data)


def main():
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract.log')
    rig=load_rig(OUT/'rig_data.npz');old=load_rig(SOURCE/'rig_data.npz')
    restore_original_weights(OUT/'rigged.glb',rig,old)
    run_script(Settings(),'export_rig_data',input=str(OUT/'rigged.glb'),out=str(OUT/'rig_data.npz'),log_path=OUT/'extract_restored.log')
    rig=load_rig(OUT/'rig_data.npz')
    feature=lambda r:np.c_[r.verts_world/r.diag,r.weights]
    # Geometry changed, so the world-diagonal normalization must stay identical
    # when matching source vertices across duplicate UV/normal splits.
    tree=cKDTree(np.c_[rig.verts_world/old.diag,rig.weights])
    distance,mapping=tree.query(feature(old))
    if distance.max()>1e-5:raise ValueError('Original surface/weights not preserved')
    np.save(OUT/'source_vertex_mapping.npy',mapping)
    shutil.copy2(SOURCE/'run.bvh',OUT/'run.bvh')
    export_skeletal(Settings(),OUT/'rigged.glb',OUT/'run.bvh',OUT,preview=False,loop=True,bake_npz=OUT/'bake.npz',log_dir=OUT)
    preserve(OUT/'rigged.glb',OUT/'animated.glb')
    quality=check_export(Settings(),OUT/'rig_data.npz',{'glb':str(OUT/'animated.glb')},OUT/'quality',frames=85,fps=72,playback='loop',expected=OUT/'bake.npz',first_frame=0)
    for group,file in [('poses','heldout_poses.npz'),('challenge','challenge_poses.npz')]:
        poses=np.load(SOURCE/file);shutil.copy2(SOURCE/file,OUT/file)
        shutil.copytree(SOURCE/group/'before',OUT/group/'before',dirs_exist_ok=True)
        p=OUT/group/'after';p.mkdir(parents=True,exist_ok=True)
        bvh.write(build_bvh(rig,poses['R'],poses['t'],24),p/'poses.bvh')
        export_skeletal(Settings(),OUT/'rigged.glb',p/'poses.bvh',p,preview=False,bake_npz=p/'bake.npz',log_dir=p)
    actual=vcache.load(OUT/'quality/glb_reimport.npz');mapped=dict(actual,verts=actual['verts'][:,mapping],faces=old.faces)
    before=vcache.load(SOURCE/'quality/glb_reimport.npz')
    original=load_rig('runs/salvage-pear/rig/rig_data.npz')
    previous=load_rig(BASE/'full_hip_multipose/rig_data.npz')
    frozen=evaluate_mesh(previous,mapped,playback='loop')
    (OUT/'frozen_region_quality.json').write_text(json.dumps(frozen,indent=2)+'\n')
    report={'status':quality['status'],'same_bvh_bytes':sha256(SOURCE/'run.bvh')==sha256(OUT/'run.bvh'),
            'original_surface_matching_max_error':float(distance.max()),'source_vertices':len(old.verts_world),'exported_vertices':len(rig.verts_world),
            'source_triangles':len(old.faces),'exported_triangles':len(rig.faces),
            'original_surface_actual_motion_max_error_pct_diag':float(np.linalg.norm(mapped['verts']-before['verts'],axis=-1).max()/old.diag*100),
            'original_region_strain':strain_report(original,mapped['verts'][:-1]),
            'frozen_region_failures':frozen['failed_checks'],
            'geometry_change':'Two integrated inner cuff extrusions, 30 quads / 60 added triangles; original surface positions and skinning preserved.',
            'limitations':['Contact and dense acceleration remain unresolved.','Generic deformation checks include added inner fabric and do not imply collision-free clothing.']}
    (OUT/'export_result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
