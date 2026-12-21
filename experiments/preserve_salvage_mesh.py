"""Retain the neutral GLB mesh payload when Blender splits seam vertices on export.

Animation/skeleton stay in the exported document. Explicit name/order/material
checks prevent transferring skin attributes onto a different skeleton.
"""
import copy
import json
from pathlib import Path
import struct


def read(path):
    data=Path(path).read_bytes();magic,version,size=struct.unpack_from('<III',data)
    if magic!=0x46546c67 or version!=2 or size!=len(data):raise ValueError('Invalid GLB')
    n,kind=struct.unpack_from('<II',data,12)
    if kind!=0x4e4f534a:raise ValueError('Missing GLB JSON')
    doc=json.loads(data[20:20+n]);offset=20+n
    length,kind=struct.unpack_from('<II',data,offset)
    if kind!=0x004e4942 or len(doc['buffers'])!=1:raise ValueError('Expected single binary buffer')
    return doc,data[offset+8:offset+8+length]


def preserve(neutral,animated):
    src,sbin=read(neutral);dst,dbin=read(animated)
    if len(src['meshes'])!=len(dst['meshes']) or len(src['skins'])!=len(dst['skins']):raise ValueError('Asset mismatch')
    for a,b in zip(src['skins'],dst['skins']):
        if [src['nodes'][i]['name'] for i in a['joints']]!=[dst['nodes'][i]['name'] for i in b['joints']]:raise ValueError('Skin joint order mismatch')
    if src.get('materials')!=dst.get('materials'):raise ValueError('Material mismatch')
    view_offset=len(dst['bufferViews']);accessor_offset=len(dst['accessors']);byte_offset=len(dbin)
    for view in src['bufferViews']:
        v=copy.deepcopy(view);v['buffer']=0;v['byteOffset']=v.get('byteOffset',0)+byte_offset;dst['bufferViews'].append(v)
    for accessor in src['accessors']:
        a=copy.deepcopy(accessor)
        if 'sparse' in a:raise ValueError('Sparse accessors require separate remapping')
        if 'bufferView' in a:a['bufferView']+=view_offset
        dst['accessors'].append(a)
    dst['meshes']=copy.deepcopy(src['meshes'])
    source_meshes={node['name']:node['mesh'] for node in src['nodes'] if 'mesh' in node}
    for node in dst['nodes']:
        if 'mesh' in node:
            if node.get('name') not in source_meshes:raise ValueError('Mesh node name mismatch')
            node['mesh']=source_meshes[node['name']]
    for mesh in dst['meshes']:
        for primitive in mesh['primitives']:
            primitive['indices']+=accessor_offset
            primitive['attributes']={k:v+accessor_offset for k,v in primitive['attributes'].items()}
            if 'targets' in primitive:raise ValueError('Morph targets require remapping')
    binary=dbin+sbin;dst['buffers'][0]['byteLength']=len(binary)
    js=json.dumps(dst,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
    binary+=b'\0'*((-len(binary))%4)
    output=struct.pack('<III',0x46546c67,2,12+8+len(js)+8+len(binary))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(binary),0x004e4942)+binary
    Path(animated).write_bytes(output)
