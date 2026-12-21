"""Validate the independent calibration and reject regressions in the hop refit."""
from pathlib import Path
import io
import json
import struct
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibrate_dog_skintokens import ROOT, OUT, BASE, load_rig, sha, save, measure, CHAINS


def read(p):return json.loads(p.read_text())


def glb(path):
    raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0]
    return json.loads(raw[20:20+n]),raw[28+n:]


def images(path):
    g,b=glb(path);out=[]
    for im in g.get('images',[]):
        v=g['bufferViews'][im['bufferView']];start=v.get('byteOffset',0)
        a=np.array(Image.open(io.BytesIO(b[start:start+v['byteLength']])).convert('RGBA'))
        import hashlib
        out.append((a.shape,hashlib.sha256(a.tobytes()).hexdigest()))
    return out


def main():
    p=OUT/'hop/orientation';r=load_rig(BASE/'rig_data.npz');c=load_rig(OUT/'rig_data.npz')
    original=dict(np.load(BASE/'rig_data.npz'));candidate=dict(np.load(OUT/'rig_data.npz'))
    for n in original:
        if n!='weights':assert np.array_equal(original[n],candidate[n]),n
    assert (c.weights>=0).all() and abs(c.weights.sum(1)-1).max()<2e-7
    assert (c.weights>0).sum(1).max()<=4 and np.all(c.weights[r.weights==0]==0)
    _,ix,inv=np.unique(r.verts_arm.round(6),axis=0,return_index=True,return_inverse=True)
    assert np.array_equal(c.weights,c.weights[ix][inv])
    protocol=read(OUT/'protocol.json')
    for name,h in protocol['hashes'].items():assert sha(ROOT/name)==h,name
    for folder in [OUT/'hop',p]:
        f=read(folder/'fit-protocol.json')
        for name,filename in [('annotations','annotations.json'),('rig','rig_data.npz'),('rest','rest.npz')]:
            assert sha(folder/filename)==f['frozen'][name],name
        assert sha(OUT/'hop/executed-fit.py')==f['frozen']['script']
        for field in ['matrix','scale','shift']:
            assert np.allclose(read(folder/'camera.json')[field],read(BASE/'camera.json')[field],atol=1e-12,rtol=0)
    # Current X hinges are close to the rest-chain bend-plane normals. This is
    # a consistency audit, not a measurement of anatomical joint axes or limits.
    hinge={}
    for name,chain in CHAINS.items():
        for j,k in zip(chain[1:-1],chain[2:]):
            a=r.heads[j]-r.heads[r.parents[j]];b=r.heads[k]-r.heads[j]
            normal=np.cross(a,b);normal/=np.linalg.norm(normal)
            hinge[r.bone_names[j]]=dict(chain=name,rest_plane_normal=normal.tolist(),
                acute_angle_to_current_x_degrees=float(np.rad2deg(np.arccos(abs(normal[0])))))
    save('hinge-audit.json',dict(joints=hinge,changed=False,
        limitation='Rest-chain geometry only. Cannot establish physical pivot centers, range or hidden motion. No automatic pivot adjustment justified by this audit.'))
    before=measure(r,np.load(BASE/'evaluated.npz')['vertices'])
    after=measure(r,np.load(p/'evaluated.npz')['vertices'])
    comparisons={}
    for name in before:
        a=np.array(before[name]['p95_log_strain']);b=np.array(after[name]['p95_log_strain'])
        comparisons[name]=dict(before=before[name],after=after[name],
            strain_allowance_pass=bool(np.all(b<=a*1.1+.01)),
            worst_regression_frame=15+int((b-a).argmax()),max_regression=float((b-a).max()))
    source0=read(BASE/'fit-metrics.json')['source_visible_p95_pixels']
    source1=read(p/'fit-metrics.json')['source_visible_p95_pixels']
    asset=p/'dog-turn-hop-structure.glb';g,_=glb(asset)
    assert len(g['skins'])==1 and len(g['skins'][0]['joints'])==31 and len(g['animations'])==1
    assert not any(primitive.get('targets') for mesh in g['meshes'] for primitive in mesh['primitives'])
    duration=max(g['accessors'][s['input']]['max'][0] for a in g['animations'] for s in a['samplers'])
    assert abs(duration-4/6)<1e-6
    assert images(asset)==images(ROOT/'assets/gen/dog_actionmesh/dog.glb')
    rt=read(p/'roundtrip.json');assert rt['passed'] and rt['asset_sha256']==sha(asset)
    # Independent engine import, actual native bone animation plus imported bind.
    binary=OUT/'godot_check/vertices.bin';meta=read(Path(str(binary)+'.json'))
    vertices=np.fromfile(binary,dtype='<f4').reshape(meta['frames'],meta['vertices'],3)
    rest=np.fromfile(str(binary)+'.rest.bin',dtype='<f4').reshape(-1,3)
    distances,index=cKDTree(r.verts_world).query(rest)
    expected=np.load(p/'export-reference60.npy')
    errors=np.linalg.norm(vertices-expected[:,index],axis=-1)
    engine=dict(engine=meta['engine'],method=meta['method'],import_bake_fps=meta['import_bake_fps'],
        evaluation_fps=meta['fps'],frames=meta['frames'],sample_times=(np.arange(meta['frames'])/meta['fps']).tolist(),
        duration=meta['duration'],rest_error=float(distances.max()),max_skin_error=float(errors.max()),
        per_frame_errors=errors.max(1).tolist(),threshold=1e-4,
        passed=bool(distances.max()<1e-5 and errors.max()<1e-4),asset_sha256=sha(asset),
        limitations='Headless Godot bone evaluation and CPU skinning with imported binds; no rendered game-engine playback/contact acceptance.')
    save('godot-roundtrip.json',engine)
    assert engine['passed'],engine['max_skin_error']
    for view in ['source','opposite','quarter']:
        for overlay in ['', '-bones']:
            for slow,fps in [('', '6/1'),('-slow','2/1')]:
                movie=OUT/f'comparison-{view}{overlay}{slow}.mp4'
                info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                    '-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(movie)]))['streams'][0]
                assert int(info['nb_read_frames'])==5 and info['avg_frame_rate']==fps
                subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],check=True)
    cal=read(OUT/'calibration-metrics.json');reg=read(OUT/'frozen-motion-regressions.json')
    save('validation.json',dict(technical_status='representation_and_parity_passed',
        calibration_probe_gates=cal['gates'],frozen_motion_regression_pass={k:v['all_regions_pass'] for k,v in reg.items()},
        same_mesh_and_skeleton_exact=True,seam_weights_exact=True,normalized_max_four_existing_influences=True,
        camera_frozen=True,original_inputs_hashes_verified=True,texture_pixels_exact=True,
        joints=31,skins=1,morphs=0,duration_seconds=duration,blender_roundtrip=rt,engine_roundtrip=engine,
        refit_source_p95_pixels=dict(baseline=source0,candidate=source1,gate_pass=source1<=source0+2),
        refit_regions=comparisons,
        refit_region_gate_pass=all(x['strain_allowance_pass'] for x in comparisons.values()),
        motion_status='rejected',deformation_status='partial_improvement_unqualified',
        cloud_gpu_calls=0,new_skintokens_calls=0,
        limitations='Dog-specific synthetic profile; no general anatomy, contacts, full sequence, loop or rendered engine validation.'))
    print('Engine max error',engine['max_skin_error'],'source p95',source0,source1)
    print('Refit failing regions',[n for n,c in comparisons.items() if not c['strain_allowance_pass']])


if __name__=='__main__':main()
