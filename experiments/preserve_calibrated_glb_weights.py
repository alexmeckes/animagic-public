"""Retain calibrated small influences omitted by Blender's 1e-4 export cutoff.

Only the reusable neutral rig is changed. Keep the original exporter output,
and require unambiguous position matches with identical seam-copy weights.
"""
from pathlib import Path
import hashlib
import json
import struct
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.rig import load_rig
OUT=ROOT/'experiments/out/dog_skintokens_calibration'
path=OUT/'calibrated-rig.glb';backup=OUT/'calibrated-rig-exporter-original.glb'
assert not backup.exists(),'Preserve serialized candidate'
raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];g=json.loads(raw[20:20+n]);data=bytearray(raw[28+n:])
r=load_rig(OUT/'rig_data.npz')


def array(i):
    a=g['accessors'][i];view=g['bufferViews'][a['bufferView']]
    dtype=np.dtype({5126:'<f4',5123:'<u2',5121:'u1'}[a['componentType']]);cols={'VEC3':3,'VEC4':4}[a['type']]
    return np.ndarray((a['count'],cols),dtype=dtype,buffer=data,
        offset=view.get('byteOffset',0)+a.get('byteOffset',0),
        strides=(view.get('byteStride',cols*dtype.itemsize),dtype.itemsize))


assert len(g['skins'])==1 and not g.get('animations')
names=[g['nodes'][i]['name'] for i in g['skins'][0]['joints']]
rig_to_gltf=np.array([names.index(x) for x in r.bone_names])
tree=cKDTree(r.verts_world);changed=0
for mesh in g['meshes']:
    for primitive in mesh['primitives']:
        a=primitive['attributes'];positions=array(a['POSITION']).copy()[:,[0,2,1]];positions[:,1]*=-1
        distance,index=tree.query(positions);assert distance.max()<1e-6
        # A close match must not silently choose among differently bound corners.
        for point,idx in zip(positions,index):
            nearby=tree.query_ball_point(point,1e-6)
            assert np.max(abs(r.weights[nearby]-r.weights[idx]))<1e-6
        support=np.argsort(-r.weights[index],axis=1,kind='stable')[:,:4]
        weights=np.take_along_axis(r.weights[index],support,axis=1)
        joints=array(a['JOINTS_0']);old=array(a['WEIGHTS_0'])
        changed+=int(np.any(abs(old-weights)>1e-7,axis=1).sum())
        joints[:]=rig_to_gltf[support];old[:]=weights
        for name in ['JOINTS_0','WEIGHTS_0']:
            accessor=g['accessors'][a[name]]
            assert 'min' not in accessor and 'max' not in accessor
backup.write_bytes(raw);result=raw[:28+n]+bytes(data);assert len(result)==len(raw);path.write_bytes(result)
(OUT/'weight-serialization.json').write_text(json.dumps(dict(
    reason='Blender 5.1 exporter primitive_extract.py drops influences below 0.0001; observed maximum weight discrepancy 9.8967e-5.',
    policy='Replace only JOINTS_0 and WEIGHTS_0 data with calibrated original supports. Mesh/bind/texture bytes untouched; seam ambiguity rejected.',
    changed_rows=changed,original_sha256=hashlib.sha256(raw).hexdigest(),
    corrected_sha256=hashlib.sha256(result).hexdigest()),indent=2)+'\n')
