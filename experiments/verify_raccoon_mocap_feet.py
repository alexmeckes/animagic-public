"""Verify the delivered smoothed raccoon against the frozen in-memory skin."""
from pathlib import Path
import sys,json,subprocess,hashlib
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
from animagic.rig import load_rig
from transfer_sam_salvage import skin
OUT=ROOT/'experiments/out/raccoon_mocap_feet_bounded'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
    probe=OUT/'godot-probe';probe.mkdir(exist_ok=True);(probe/'project.godot').write_text('config_version=5\n')
    binary=probe/'sample.bin'
    with (probe/'run.log').open('w') as log:
        subprocess.run(['/opt/homebrew/bin/godot','--headless','--path',str(probe),'--script',str(ROOT/'experiments/sample_sam_game_action.gd'),'--',str(OUT/'raccoon-mocap-feet-smooth.glb'),str(binary),'96','48','select_action','MoCap raccoon walk - feet smoothed'],stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=json.loads(Path(str(binary)+'.json').read_text());r=load_rig(ROOT/'runs/raccoon-fresh/rig/rig_data.npz');m=np.load(OUT/'smooth/motion.npz')
    rest=np.fromfile(str(binary)+'.rest.bin',dtype=np.float32).reshape(-1,3);distance,index=cKDTree(rest).query(r.verts_arm)
    actual=np.fromfile(binary,dtype=np.float32).reshape(meta['frames'],meta['vertices'],3);expected=skin(r,m['R'],m['position']);error=np.linalg.norm(actual[::2,index]-expected,axis=-1);height=float(np.ptp(r.verts_arm[:,2]))
    assert meta['frames']==765;assert distance.max()<1e-5;assert error.max()/height<.001
    record=dict(status='passed_export_fidelity_only',engine=meta['engine'],method=meta['method'],sampled_frames=765,sampled_fps=96,compared_baked_frames=383,baked_fps=48,rest_max_error=float(distance.max()),surface_max_error=float(error.max()),surface_max_error_over_height=float(error.max()/height),limits='Imported engine transforms evaluated by CPU skinning, not rendered gameplay/contact qualification',hashes={'glb':sha(OUT/'raccoon-mocap-feet-smooth.glb'),'motion':sha(OUT/'smooth/motion.npz')})
    save('engine-roundtrip.json',record)
    protocol=json.loads((OUT/'protocol.json').read_text())
    for label,path in [('baseline',ROOT/'experiments/out/raccoon_mocap_walk/geometric/motion.npz'),('rig',ROOT/'runs/raccoon-fresh/rig/rig_data.npz'),('script',ROOT/'experiments/smooth_raccoon_mocap_feet.py')]:assert sha(path)==protocol['hashes'][label]
    metrics=json.loads((OUT/'metrics.json').read_text());assert metrics['bounded_cleanup_gates']=='passed'
    media={}
    for name,fps in [('comparison.mp4',48),('comparison-half-speed.mp4',24)]:
        report=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,width,height,duration','-of','json',str(OUT/name)]))['streams'][0]
        assert int(report['nb_frames'])==383;assert report['r_frame_rate']==f'{fps}/1';media[name]=report
    save('validation.json',dict(status='passed_technical_and_bounded_cleanup_checks',source_hashes='unchanged',engine=record,media=media,limitations='Not an acceptance of root motion, ground contact, paw shape, skin challenge poses, loop closure or generalization'))
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
