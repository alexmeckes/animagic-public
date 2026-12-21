"""Shade hidden cuff surfaces without changing the mesh, skin or motion."""
import json
import struct
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from animagic.rig import load_rig
from experiments.preserve_salvage_mesh import read


def tone(path: Path):
    doc, binary = read(path)
    original_binary = binary
    materials = [m for m in doc['materials'] if m.get('name') == 'CuffInterior']
    if len(materials) != 1:
        raise ValueError('Expected the inspected cuff interior material')
    material = materials[0]
    # The small inside patch was catching bright light and looked like a hole.
    # A dark unlit interior is intentional for this hidden overlap surface.
    material['pbrMetallicRoughness']['baseColorFactor'] = [.005, .005, .005, 1]
    material['pbrMetallicRoughness']['roughnessFactor'] = 1
    material.setdefault('extensions', {})['KHR_materials_unlit'] = {}
    used = doc.setdefault('extensionsUsed', [])
    if 'KHR_materials_unlit' not in used: used.append('KHR_materials_unlit')
    # The ray-inspected bright band is intact trouser geometry with an almost
    # white source texture under the boot collar. Tint only this hidden garment
    # band, feathering upward. Boot components and all geometry stay unchanged.
    rig = load_rig(path.parent/'rig_data.npz')
    unique, inverse = np.unique(np.round(rig.verts_world, 6), axis=0, return_inverse=True)
    faces = inverse[rig.faces]
    edges = np.r_[faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]]
    _, labels = connected_components(coo_matrix((np.ones(len(edges)), (edges[:,0], edges[:,1])),
                                                shape=(len(unique),len(unique))), directed=False)
    primitives = doc['meshes'][0]['primitives']
    counts = [doc['accessors'][p['attributes']['POSITION']]['count'] for p in primitives]
    if len(counts)!=2 or sum(counts)!=len(rig.verts_world): raise ValueError('Unexpected inspected cuff topology')
    garment = labels[inverse[counts[0]]]
    strength = np.clip((.13-rig.verts_world[:,2])/.01, 0, 1)*(labels[inverse]==garment)
    color = np.ones((counts[0],4),dtype='<f4')
    color[:,:3] = 1-strength[:counts[0],None]*(1-np.array([.18,.06,.025]))
    primitive = primitives[0]
    binary = bytearray(binary)
    if 'COLOR_0' in primitive['attributes']:
        accessor = doc['accessors'][primitive['attributes']['COLOR_0']]
        view = doc['bufferViews'][accessor['bufferView']]
        if accessor['componentType']!=5126 or accessor['count']!=len(color) or accessor['type']!='VEC4':
            raise ValueError('Unexpected existing color accessor')
        start=view.get('byteOffset',0)+accessor.get('byteOffset',0)
        binary[start:start+color.nbytes]=color.tobytes()
    else:
        start=len(binary);binary.extend(color.tobytes())
        view=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':color.nbytes})
        accessor=len(doc['accessors']);doc['accessors'].append({'bufferView':view,'componentType':5126,'count':len(color),'type':'VEC4'})
        primitive['attributes']['COLOR_0']=accessor
        assert bytes(binary[:len(original_binary)])==original_binary
    doc['buffers'][0]['byteLength']=len(binary)
    raw = json.dumps(doc, separators=(',', ':')).encode()
    raw += b' '*((-len(raw))%4)
    path.write_bytes(struct.pack('<III', 0x46546c67, 2, 28+len(raw)+len(binary)) +
                     struct.pack('<II', len(raw), 0x4e4f534a)+raw+
                     struct.pack('<II', len(binary), 0x004e4942)+binary)
    assert read(path)[1] == binary
    return {'existing_binary_bytes_preserved': bytes(binary[:len(original_binary)])==original_binary,
            'garment_band_vertices_tinted': int(np.count_nonzero(strength[:counts[0]])),
            'tint_fade_z': [.12,.13], 'lining': 'Dark unlit interior',
            'reason': 'Ray inspection identified intact, near-white trouser faces behind the boot collar; geometry is not a hole.'}


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('path',type=Path)
    tone(p.parse_args().path)
