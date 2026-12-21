"""Validate exact texture pixels and independent Godot skeletal playback samples."""
from pathlib import Path
import io, json, struct, hashlib
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_landing_rig'
FIT = OUT / 'delivery'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def images(path):
    b = path.read_bytes()
    n = struct.unpack_from('<I', b, 12)[0]
    g = json.loads(b[20:20+n])
    binary = b[28+n:]
    output = []
    for image in g.get('images', []):
        view = g['bufferViews'][image['bufferView']]
        offset = view.get('byteOffset', 0)
        data = np.array(Image.open(io.BytesIO(binary[offset:offset+view['byteLength']])).convert('RGBA'))
        output.append(dict(shape=list(data.shape), pixel_sha256=hashlib.sha256(data.tobytes()).hexdigest()))
    return output

def main():
    binary = OUT / 'godot_check/delivery192.bin'
    meta = json.loads(Path(str(binary)+'.json').read_text())
    vertices = np.fromfile(binary, dtype='<f4').reshape(meta['frames'], meta['vertices'], 3)
    rest = np.fromfile(str(binary)+'.rest.bin', dtype='<f4').reshape(-1, 3)
    expected = np.load(FIT / 'export-reference60.npy')
    distance, index = cKDTree(expected[0]).query(rest)
    errors = np.linalg.norm(vertices - expected[:, index], axis=-1)
    assert np.isfinite(vertices).all()
    report = dict(engine=meta['engine'], method=meta['method'], frames=meta['frames'], fps=meta['fps'],
        import_bake_fps=meta['import_bake_fps'], duration=meta['duration'],
        rest_max_error=float(distance.max()), maximum_vertex_error=float(errors.max()),
        native_max_error=float(errors[::10].max()), p95_vertex_error=float(np.percentile(errors, 95)),
        per_frame_max_error=errors.max(1).tolist(), threshold=1e-4,
        passed=bool(distance.max()<1e-5 and errors.max()<1e-4),
        glb_sha256=sha(FIT/'dog-skintokens-hurdle.glb'),
        limits='Godot headless animation evaluation and CPU skin evaluation using actual imported binds; no visual engine playback or contact/collision qualification')
    (FIT / 'godot-roundtrip.json').write_text(json.dumps(report, indent=2)+'\n')
    original = images(ROOT / 'experiments/out/dog_actionmesh_hurdle_landing_repair/original-generated.glb')
    exported = images(FIT / 'dog-skintokens-hurdle.glb')
    (FIT/'texture-check.json').write_text(json.dumps(dict(original=original, exported=exported, original_texture_pixels_exact=original==exported), indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='per_frame_max_error'}, indent=2))
    assert report['passed'] and original == exported

if __name__ == '__main__': main()
