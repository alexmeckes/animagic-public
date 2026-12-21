"""One selected subject, native timing, full Body4D and raw frame evidence."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path('/workspace/animagic_sam_body4d')
SOURCE=ROOT/'source'
sys.path.insert(0,str(SOURCE))
sys.path.insert(0,str(SOURCE/'scripts'))


def save(p,x):
    p.write_text(json.dumps(x,indent=2,default=str)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('case',choices=['control','fall','calibration-standing','calibration-reaching','calibration-prone','human-fall','human-fall-camera','human-roll','human-jump-turn','human-suite-walk','human-suite-run','human-suite-jump','human-suite-use'])
    p.add_argument('--camera-mode',choices=['batch','clip'],default='batch');a=p.parse_args()
    d=ROOT/'cases'/a.case
    meta=json.loads((d/'input.json').read_text());video=d/'input.mp4'
    assert hashlib.sha256(video.read_bytes()).hexdigest()==meta['sha256']
    out=d/'output';out.mkdir(exist_ok=True)
    assert not (out/'started.json').exists(),'Prior inference attempted: preserve results; no silent retry.'
    import numpy as np
    import torch
    import cv2
    import offline_app as upstream
    assert torch.cuda.is_available()
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);T=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(3));h=int(cap.get(4));cap.release()
    assert fps==meta['fps'] and T==meta['frames']
    torch.manual_seed(23);np.random.seed(23)
    before=time.time()
    # Same body/FOV initialization as upstream, omitting its unused automatic
    # person detector. Every reconstruction bbox comes from propagated masks.
    def build_selected_body(cfg):
        from models.sam_3d_body.tools.build_fov_estimator import FOVEstimator
        model,model_cfg=upstream.load_sam_3d_body(cfg.sam_3d_body.ckpt_path,device=torch.device('cuda'),mhr_path=cfg.sam_3d_body.mhr_path)
        return upstream.SAM3DBodyEstimator(sam_3d_body_model=model,model_cfg=model_cfg,human_detector=None,human_segmentor=None,fov_estimator=FOVEstimator(name='moge2',device=torch.device('cuda'),path=cfg.sam_3d_body.fov_path))
    upstream.build_sam3_3d_body_config=build_selected_body
    app=upstream.OfflineApp(str(ROOT/'config.yaml'))
    app.OUTPUT_DIR=str(out)
    assert app.CONFIG.completion.enable
    stages=[]
    def counted_pipeline(name,pipeline):
        def call(*args,**kwargs):
            row=dict(stage=name,start=time.time(),completed=False)
            stages.append(row);save(out/'completion-calls.json',stages)
            result=pipeline(*args,**kwargs)
            row.update(completed=True,seconds=time.time()-row['start'])
            save(out/'completion-calls.json',stages)
            return result
        return call
    app.pipeline_mask=counted_pipeline('amodal_segmentation',app.pipeline_mask)
    app.pipeline_rgb=counted_pipeline('rgb_completion',app.pipeline_rgb)
    audit=[]
    def evidence_save(outputs,faces,image_path,id_current):
        frame=int(Path(image_path).stem)
        row=dict(frame=frame,time=frame/fps,ids=[] if id_current is None else list(id_current),missing=outputs is None or len(outputs)==0)
        if outputs is not None:
            for idx,person in enumerate(outputs):
                arrays={}
                for k,v in person.items():
                    if torch.is_tensor(v):v=v.detach().cpu().numpy()
                    if isinstance(v,(np.ndarray,np.number,int,float,list,tuple)):
                        v=np.asarray(v)
                        if v.dtype.kind in 'fiu':
                            assert np.isfinite(v).all(),(frame,k)
                            arrays[k]=v
                folder=out/'raw'/str(id_current[idx]);folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/f'{frame:08d}.npz',**arrays)
                if not (out/'faces.npy').exists():np.save(out/'faces.npy',faces)
        audit.append(row);save(out/'frame-audit.json',audit)
    original_process=upstream.process_image_with_mask
    clip_camera=None
    camera_batches=[]
    def process_with_evidence(estimator,image_paths,*args,**kwargs):
        nonlocal clip_camera
        if a.camera_mode=='clip':
            assert kwargs.get('cam_int') is None,'Do not replace an explicitly supplied camera.'
            if clip_camera is None:
                image=cv2.cvtColor(cv2.imread(str(image_paths[0])),cv2.COLOR_BGR2RGB)
                clip_camera=estimator.fov_estimator.get_cam_intrinsics(image).detach().clone()
                assert tuple(clip_camera.shape)==(1,3,3) and torch.isfinite(clip_camera).all()
                save(out/'clip-camera.json',dict(mode='one_first_frame_estimate',frame=int(Path(image_paths[0]).stem),
                    image_sha256=hashlib.sha256(Path(image_paths[0]).read_bytes()).hexdigest(),
                    intrinsics=clip_camera.cpu().tolist(),source_sha256=meta['sha256'],
                    limits='Estimated intrinsics, not calibrated gravity, extrinsics or ground truth.'))
            kwargs['cam_int']=clip_camera.clone()
            camera_batches.append(dict(frames=[int(Path(f).stem) for f in image_paths],intrinsics=clip_camera.cpu().tolist()))
            save(out/'camera-batches.json',camera_batches)
        outputs,ids,empty=original_process(estimator,image_paths,*args,**kwargs)
        valid=0
        for frame,path in enumerate(image_paths):
            if frame in empty:
                evidence_save(None,estimator.faces,path,None)
            else:
                evidence_save(outputs[valid],estimator.faces,path,ids[valid]);valid+=1
        return outputs,ids,empty
    # Save the whole body's numeric batch before any upstream rendering/PLY I/O.
    upstream.process_image_with_mask=process_with_evidence
    def native_video(folder,output_filename,**unused):
        frames=sorted(Path(folder).glob('*.jpg'))
        assert len(frames)==T,(len(frames),T)
        subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-start_number','0','-i',str(Path(folder)/'%08d.jpg'),'-c:v','libx264','-pix_fmt','yuv420p',output_filename],check=True)
    upstream.jpg_folder_to_mp4=native_video
    save(out/'started.json',dict(time=time.time(),model_load_seconds=time.time()-before,source_sha256=meta['sha256'],source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip(),fps=fps,frames=T,seed=23,completion_enabled=True,batch_size=int(app.CONFIG.sam_3d_body.batch_size),subject_prompt=meta['subject_prompt'],automatic_person_detector=False,scope='Single subject selection box only; no target rig or prior body pose. Native MHR/camera outputs, no gravity or contact correction.'))
    try:
        state=app.predictor.init_state(video_path=str(video))
        app.predictor.clear_all_points_in_video(state)
        app.RUNTIME['inference_state']=state
        box=np.array([meta['subject_prompt']['box_xyxy']],dtype=np.float32)/np.array([w,h,w,h],dtype=np.float32)
        _,ids,_,_=app.predictor.add_new_points_or_box(inference_state=state,frame_idx=0,obj_id=1,box=box)
        app.RUNTIME['out_obj_ids']=ids
        assert len(ids)==1
        app.on_mask_generation(start_frame_idx=0,max_frame_num_to_track=T)
        mask_files=sorted((out/'masks').glob('*.png'));assert len(mask_files)==T
        coverage=[dict(frame=int(f.stem),pixels=int((cv2.imread(str(f),0)>0).sum())) for f in mask_files]
        save(out/'mask-coverage.json',coverage)
        assert all(x['pixels']>0 for x in coverage),'Missing segmented subject; retain masks and stop.'
        with torch.autocast('cuda',enabled=False):
            preview=app.on_4d_generation()
        assert len(audit)==T and sorted(x['frame'] for x in audit)==list(range(T))
        save(out/'complete.json',dict(frames=T,fps=fps,elapsed_seconds=time.time()-before,peak_gpu_bytes=torch.cuda.max_memory_allocated(),missing_body_frames=[x['frame'] for x in audit if x['missing']],preview=preview,completion_enabled=True,completion_files=len(list((out/'completion').rglob('*'))) if (out/'completion').exists() else None,status='inference_completed_needs_visual_review'))
    except Exception as exc:
        save(out/'error.json',dict(type=type(exc).__name__,message=str(exc)))
        raise


if __name__=='__main__':main()
