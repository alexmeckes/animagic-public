"""Export and qualify saved weights through an identical, index-preserving route."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw

from animagic.blender_runner import run_script
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.stages.cleanup import motion_vertices
from animagic.stages.rig_quality import evaluate_rig, limb_groups, qualify, pose_sheet
from experiments.exp_skintokens_seams import OUT, BASE, dump
from experiments.skintokens_seams import average_to_seams


def sorted_faces(faces):
    faces = np.sort(faces, axis=1)
    return faces[np.lexsort(faces.T)]


def top_four(weights):
    indices = np.argsort(-weights, axis=1)[:, :4]
    result = np.zeros_like(weights)
    np.put_along_axis(result, indices, np.take_along_axis(weights, indices, axis=1), axis=1)
    result /= result.sum(1, keepdims=True)
    # Match the existing GLB exporter's negligible-influence cutoff.
    result[result < 1e-4] = 0
    return result / result.sum(1, keepdims=True)


def patch_skin(source, destination, reference, weights):
    """Replace only JOINTS_0/WEIGHTS_0 in this one-primitive experiment GLB."""
    data = bytearray(Path(source).read_bytes())
    length, kind = struct.unpack_from('<II', data, 12)
    assert kind == 0x4e4f534a
    doc = json.loads(data[20:20+length])
    binary_start = 20+length+8
    assert len(doc['meshes']) == len(doc['skins']) == 1
    assert len(doc['meshes'][0]['primitives']) == 1
    primitive = doc['meshes'][0]['primitives'][0]
    assert 'JOINTS_1' not in primitive['attributes'] and 'WEIGHTS_1' not in primitive['attributes']
    def accessor(index):
        a = doc['accessors'][index]; v = doc['bufferViews'][a['bufferView']]
        assert not a.get('sparse') and not a.get('normalized')
        dtype = {5126:'<f4', 5123:'<u2', 5121:'u1'}[a['componentType']]
        assert a['type'] == 'VEC4' and a['count'] == len(weights)
        item = np.dtype(dtype).itemsize
        return np.ndarray((a['count'], 4), dtype=dtype, buffer=data,
                          offset=binary_start+v.get('byteOffset', 0)+a.get('byteOffset', 0),
                          strides=(v.get('byteStride', item*4), item))
    joints = accessor(primitive['attributes']['JOINTS_0'])
    values = accessor(primitive['attributes']['WEIGHTS_0'])
    names = [doc['nodes'][i]['name'] for i in doc['skins'][0]['joints']]
    columns = [reference.bone_names.index(n) for n in names]
    existing = np.zeros_like(weights)
    np.add.at(existing, (np.arange(len(weights))[:, None], np.asarray(columns)[joints]), values)
    if not np.allclose(existing, reference.weights, atol=2e-7, rtol=0):
        raise ValueError('GLB rows/joint mapping do not match the inspected reference')
    reordered = weights[:, columns]
    selected = np.argsort(-reordered, axis=1)[:, :4]
    joints[:] = selected
    values[:] = np.take_along_axis(reordered, selected, axis=1)
    Path(destination).write_bytes(data)


def surface_payload(path):
    """Inspect actual GLB geometry/UV/material/image payloads, excluding skin."""
    data = Path(path).read_bytes()
    length, kind = struct.unpack_from('<II', data, 12)
    assert kind == 0x4e4f534a
    doc = json.loads(data[20:20+length])
    offset = 20+length
    bin_length, kind = struct.unpack_from('<II', data, offset)
    assert kind == 0x004e4942
    binary = data[offset+8:offset+8+bin_length]
    def view(index):
        v = doc['bufferViews'][index]
        return binary[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']]
    def accessor(index):
        a = doc['accessors'][index]; v = doc['bufferViews'][a['bufferView']]
        dtype = {5126:'<f4', 5125:'<u4', 5123:'<u2', 5121:'u1'}[a['componentType']]
        width = {'SCALAR':1, 'VEC2':2, 'VEC3':3, 'VEC4':4}[a['type']]
        item = np.dtype(dtype).itemsize
        array = np.ndarray((a['count'], width), dtype=dtype, buffer=view(a['bufferView']),
                           offset=a.get('byteOffset', 0), strides=(v.get('byteStride', item*width), item))
        return array.copy()
    primitives = []
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            attrs = {k: accessor(v) for k, v in primitive['attributes'].items() if not k.startswith(('JOINTS_', 'WEIGHTS_'))}
            primitives.append({'attributes': attrs, 'indices': accessor(primitive['indices']), 'material': primitive.get('material')})
    return primitives, doc.get('materials'), [hashlib.sha256(view(i['bufferView'])).hexdigest() for i in doc.get('images', [])]


def compare_surface(a, b):
    pa, ma, ia = surface_payload(a); pb, mb, ib = surface_payload(b)
    attrs = len(pa) == len(pb)
    indices = attrs
    for x, y in zip(pa, pb):
        attrs &= x['attributes'].keys() == y['attributes'].keys()
        attrs &= all(k in y['attributes'] and np.array_equal(v, y['attributes'][k]) for k, v in x['attributes'].items())
        indices &= np.array_equal(x['indices'], y['indices'])
    return {'geometry_normals_uv_color_identical': bool(attrs), 'indices_identical': bool(indices),
            'material_definitions_identical': ma == mb,
            'embedded_image_bytes_identical': ia == ib, 'images': len(ia)}


def fixed_metrics(reference, candidate, probe, groups):
    vertices = motion_vertices(candidate, probe['R'], probe['t'])
    edges = np.unique(np.sort(np.concatenate([reference.faces[:, [0,1]], reference.faces[:, [1,2]], reference.faces[:, [2,0]]]), axis=1), axis=0)
    result = []
    for i, group in enumerate(groups):
        others = [b for j, g in enumerate(groups) if i != j for b in g['bones']]
        selected = edges[np.isin(edges, group['distal']).all(1)]
        length = np.linalg.norm(reference.verts_world[selected[:, 0]]-reference.verts_world[selected[:, 1]], axis=1)
        valid = length > reference.diag*1e-6
        selected, length = selected[valid], length[valid]
        strain = np.abs(np.linalg.norm(vertices[:, selected[:, 0]]-vertices[:, selected[:, 1]], axis=-1)/length-1)*100
        result.append({'root': reference.bone_names[group['root']], 'distal_vertices': len(group['distal']),
                       'cross_limb_weight_peak_pct': float(candidate.weights[np.ix_(group['distal'], others)].sum(1).max()*100),
                       'edge_strain_peak_pct': float(strain.max())})
    return result, vertices


def coincidence(skin, vertices, groups, diag):
    span = [float(np.ptp(skin[ids], axis=0).max()) for ids in groups]
    # Maximum separation between any two copies, over the same frozen poses.
    gap = 0.
    for ids in groups:
        points = vertices[:, ids]
        gap = max(gap, float(np.linalg.norm(points[:, :, None]-points[:, None, :], axis=-1).max()))
    return {'groups': len(groups), 'groups_weight_disagreement_over_1pct': int(np.count_nonzero(np.asarray(span) > .01)),
            'max_weight_disagreement': max(span, default=0), 'max_probe_separation_pct_diag': gap/diag*100}


def main():
    settings = Settings()
    raw = np.load(BASE/'prediction_raw.npz')
    post = np.load(OUT/'prediction_control.npz')['skin']
    seam = np.load(OUT/'prediction_seam.npz')['skin']
    surface = np.load(OUT/'surface.npz'); inverse = surface['render_to_surface']
    reference = load_rig(BASE/'raw_transfer/rig_data.npz')
    front = np.asarray(json.loads(Path('runs/goat-fresh/rig/turnaround/cameras.json').read_text())['front'])
    columns = [int(name.removeprefix('bone_')) for name in reference.bone_names]
    # Establish direct row identity using geometry AND triangle vertex incidence.
    # This deliberately avoids ambiguous nearest-copy transfer across seams.
    a, b = raw['joints'][columns], reference.arm_to_world(reference.heads)
    ac, bc = a-a.mean(0), b-b.mean(0)
    u, _, vt = np.linalg.svd(ac.T@bc); rotation = vt.T@u.T
    scale = float(np.sum((ac@rotation.T)*bc)/np.sum(ac**2))
    aligned = (raw['vertices']-a.mean(0))@rotation.T*scale+b.mean(0)
    match_error = float(np.linalg.norm(aligned-reference.verts_world, axis=1).max())
    triangle_match = np.array_equal(sorted_faces(raw['faces']), sorted_faces(reference.faces))
    if match_error > reference.diag*1e-6 or not triangle_match:
        raise ValueError('No verified direct-row render correspondence')
    _, probe = evaluate_rig(reference, front); groups = limb_groups(reference)
    _, coincident_inverse, counts = np.unique(raw['vertices'], axis=0, return_inverse=True, return_counts=True)
    coincident_groups = [np.flatnonzero(coincident_inverse == i) for i in np.flatnonzero(counts > 1)]
    seam_groups = [np.flatnonzero(inverse == i) for i in np.flatnonzero(np.bincount(inverse) > 1)]
    result = {'new_predictions': 0, 'direct_row_mapping': {'max_world_error': match_error, 'same_triangle_vertex_sets': bool(triangle_match)},
              'topology': json.loads((OUT/'topology.json').read_text()),
              'remote': json.loads((OUT/'result.json').read_text()), 'variants': {}}
    variants = {'raw_direct': raw['skin'], 'post_direct': post,
                'average_direct': average_to_seams(post, inverse), 'seam_direct': seam}
    sheets = []
    for name, skin in variants.items():
        folder = OUT/name; folder.mkdir(exist_ok=True)
        weights = top_four(skin)[:, columns]
        data = dict(np.load(BASE/'raw_transfer/rig_data.npz')); data['weights'] = weights
        target = folder/'target_weights.npz'
        np.savez_compressed(target, **data)
        glb = folder/'rigged.glb'
        patch_skin(BASE/'raw_transfer.glb', glb, reference, weights)
        rig_path = folder/'rig_data.npz'
        run_script(settings, 'export_rig_data', input=str(glb), out=str(rig_path), log_path=folder/'extract.log')
        candidate = load_rig(rig_path)
        if not np.array_equal(candidate.faces, reference.faces) or not np.allclose(candidate.verts_world, reference.verts_world, atol=1e-7):
            raise ValueError('Export changed render geometry/order')
        if not np.allclose(candidate.weights, weights, atol=1.1e-4, rtol=0):
            raise ValueError('Exported weights differ beyond GLB influence pruning tolerance')
        quality = qualify(settings, rig_path, glb, folder/'quality', front=front)
        metrics, vertices = fixed_metrics(reference, candidate, probe, groups)
        surface_audit = compare_surface(BASE/'raw_transfer.glb', glb)
        entry = {'status': quality['status'], 'failed_checks': quality['failed_checks'],
                 'fixed_raw_regions_and_poses': metrics, 'surface_preservation': surface_audit,
                 'max_export_weight_error': float(np.abs(candidate.weights-weights).max()),
                 'all_coincident_vertices': coincidence(candidate.weights, vertices, coincident_groups, reference.diag),
                 'authorized_seams': coincidence(candidate.weights, vertices, seam_groups, reference.diag),
                 'report': quality['report'], 'glb': str(glb)}
        result['variants'][name] = entry
        selected = [probe['names'].index(n) for n in ['neutral', 'crouch', 'extension']]
        sheet = folder/'comparison_poses.png'
        pose_sheet(candidate, {**probe, 'verts': vertices[selected], 'names': [probe['names'][i] for i in selected]}, sheet)
        sheets.append((name, sheet))
        dump(OUT/'evaluation.json', result)
        print(name, quality['status'], [(m['root'], round(m['edge_strain_peak_pct'], 3)) for m in metrics], entry['all_coincident_vertices'], surface_audit, flush=True)
    canvas = Image.new('RGB', (1440, 4*275), '#e6ebef'); draw = ImageDraw.Draw(canvas)
    for i, (name, sheet) in enumerate(sheets):
        draw.text((10, i*275+9), name, fill='#111827')
        canvas.paste(Image.open(sheet), (0, i*275+35))
    canvas.save(OUT/'comparison.png')
    result['decision'] = {
        'status': 'needs_review', 'promoted': False,
        'reason': 'Seam candidate passes the existing limb gate, but other coincident copies still separate under the probes. Distal limb qualification does not certify surface continuity.',
        'production_postprocessing_enabled': False,
        'review': 'Two-sided neutral, crouch and extension comparison saved; inspect surface attachment as well as distal limbs.'}
    dump(OUT/'evaluation.json', result)


if __name__ == '__main__':
    main()
