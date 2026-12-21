"""First-frame correspondence diagnostic; no later generated motion used as truth."""
import json
import cv2
import numpy as np
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.ik import select_queries
from experiments.exp_sv4d_fox import transfer_queries,image0
from experiments.salvage_fall_multiview import OUT
from experiments.salvage_goofy_fall_rdmesh import CHAR,dump,sha


def main():
    rig=load_rig(CHAR/'rig/rig_data.npz');cameras=json.loads((OUT/'cameras.json').read_text())['cameras'];reports={}
    for i,a in enumerate([0,60,120,180,240]):
        video=OUT/'outputs'/('000000_process_input.mp4' if i==0 else f'000000_v{i:03d}.mp4')
        if not video.exists() and i==0:video=OUT/'processed_input_early.mp4'
        if not video.exists():continue
        folder=OUT/'correspondence'/f'v{a}';folder.mkdir(parents=True,exist_ok=True)
        cam=PinholeCamera.from_blender(cameras[f'v{a}']);proj=np.load(OUT/'rest_views'/f'v{a}_projection.npz')
        indices,points=select_queries(proj,max_points=1000,part_of_vertex=rig.weights.argmax(1),parents=rig.parents,
            margin_px=.012*np.ptp(cam.project(rig.verts_world)[:,1]))
        report={'input_queries':len(indices),'video':str(video),'sha256':sha(video),'scope':'Initial pose correspondence only. Does not establish coherent motion, camera stability or true hidden-limb positions.'}
        try:
            q,keep,calibrated,metrics=transfer_queries(cv2.imread(str(OUT/'rest_views'/f'v{a}.png')),image0(video),cam,points,rig.verts_world[indices])
            ids=indices[keep];np.savez_compressed(folder/'queries.npz',pixels=q.astype('float32'),vert_idx=ids)
            count=np.bincount(rig.weights[ids].argmax(1),minlength=rig.n_bones)
            report.update(status='initial_matches_found',metrics=metrics,camera=calibrated.as_dict(),
                bone_query_counts={name:int(count[b]) for b,name in enumerate(rig.bone_names)},
                far_arm_query_count=int(sum(count[b] for b,n in enumerate(rig.bone_names) if n in ['R_Upperarm','R_Forearm','R_Hand'])))
        except RuntimeError as exc:report.update(status='rejected',reason=str(exc))
        dump(folder/'report.json',report);reports[f'v{a}']=report
        print(a,report['status'],report.get('far_arm_query_count',report.get('reason')),flush=True)
    dump(OUT/'correspondence/report.json',reports)


if __name__=='__main__':main()
