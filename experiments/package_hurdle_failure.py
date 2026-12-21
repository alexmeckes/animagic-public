"""Expose failed raw recovery beside source, without downstream cosmetic repair."""
from pathlib import Path
import json,hashlib,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_endframe'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 v=np.load(BASE/'output/deformations_vertices.npy');f=np.load(BASE/'output/deformations_faces.npy');H=float(np.ptp(v[0,:,2]));extent=np.ptp(v,axis=1)
 edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);rest=np.linalg.norm(v[0,edges[:,0]]-v[0,edges[:,1]],axis=1);edges=edges[rest>1e-7];rest=rest[rest>1e-7]
 ratio=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/rest
 # Fixed rest-space torso slabs, avoiding feet/tail. Descriptive surface regions, not joints.
 front=(v[0,:,1]>.41)&(v[0,:,1]<.48)&(v[0,:,2]>.10)&(v[0,:,2]<.21)
 rear=(v[0,:,1]>.69)&(v[0,:,1]<.76)&(v[0,:,2]>.10)&(v[0,:,2]<.21)
 assert min(front.sum(),rear.sum())>10
 gap=np.linalg.norm(v[:,front].mean(1)-v[:,rear].mean(1),axis=1)
 report=dict(status='rejected_raw_shape_collapse',reviewer='Codex',coverage='All31native raw poses from ±X in three sheets, compared with all121source frames. No realtime review claimed.',observations=['At frame16 (2.667s) the torso begins elongating severely. From frame17 onward the front and rear remain connected by a long flattened strip.','The source retains a compact dog torso while moving across the image.','Failure is already in ActionMesh deformation arrays; no dense transfer, skeletal fitting or new SkinTokens inference ran.'],measurements=dict(height_first=H,extent_xyz_per_frame=extent.tolist(),fore_aft_extent_ratio_to_first=(extent[:,1]/extent[0,1]).tolist(),edge_log_strain_p95_per_frame=np.percentile(abs(np.log(np.maximum(ratio,1e-8))),95,axis=1).tolist(),edge_ratio_p99_per_frame=np.percentile(ratio,99,axis=1).tolist(),torso_slab_vertex_counts=[int(front.sum()),int(rear.sum())],torso_slab_gap_ratio_to_first=(gap/gap[0]).tolist()),decision='stop_before_transfer',inference='Failure may conflate large whole-character travel with nonrigid deformation, potentially around the temporal window boundary. This is a hypothesis, not an isolated root cause.',next_bounded_hypothesis='Keep this source and raw baseline frozen. Test root-relative image conditioning with separately retained image-space trajectory, then measure reconstruction shape and source fidelity before considering restoration of global3D motion.',limits=['Slab centers are mesh-region descriptors, not anatomical joints.','Single-view2D trajectory does not uniquely establish3D world travel or ground.','No new conditioning run or repair performed in this trial.'],hashes={n:sha(BASE/n) for n in ['source.mp4','output/deformations_vertices.npy','output/deformations_faces.npy','raw-review-0.jpg','raw-review-1.jpg','raw-review-2.jpg']})
 (BASE/'raw-motion-review.json').write_text(json.dumps(report,indent=2)+'\n')
 frames=BASE/'diagnostic-frames';frames.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
 cap=cv2.VideoCapture(str(BASE/'source.mp4'))
 for i in range(121):
  ok,bgr=cap.read();assert ok
  if i%4:continue
  k=i//4;im=Image.new('RGB',(1600,670),(234,240,247));d=ImageDraw.Draw(im)
  d.text((16,14),'AI SOURCE: hurdle crossing',font=font,fill=(25,45,65));d.text((670,14),'RAW ACTIONMESH: near side',font=font,fill=(130,30,30));d.text((1140,14),'RAW: opposite side',font=font,fill=(130,30,30))
  panels=[(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)),0,640),(Image.open(BASE/'render-x'/f'{k:04d}.png'),640,480),(Image.open(BASE/'render-minus_x'/f'{k:04d}.png'),1120,480)]
  for panel,x,width in panels:
   panel=ImageOps.contain(panel,(width,540));im.paste(panel,(x+(width-panel.width)//2,60+(540-panel.height)//2))
  d.text((16,612),f'{i/24:.3f}s | 31 native recovered poses at6fps | Right panels are recovered surfaces, NOT the original rig.',font=small,fill=(25,35,50));d.text((16,638),'STOPPED before transfer / SkinTokens fitting: severe torso stretching after2.7s. No animation acceptance.',font=small,fill=(130,30,30));im.save(frames/f'{k:04d}.png')
 cap.release()
 subprocess.run(['ffmpeg','-y','-v','error','-framerate','6','-i',str(frames/'%04d.png'),'-vf','fps=24','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(BASE/'diagnostic.mp4')],check=True)
 subprocess.run(['ffmpeg','-y','-v','error','-i',str(BASE/'diagnostic.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(BASE/'diagnostic.gif')],check=True)
 source=json.loads((BASE/'source-review.json').read_text());gpu=json.loads((BASE/'run-record.json').read_text());stop=json.loads((BASE/'gpu-stop.json').read_text());assert stop['status']=='EXITED'
 result=dict(summary=dict(status='rejected_raw_recovery',export='diagnostic_only_no_original_rig_animation'),source=source,raw=report,services=dict(source_generations=2,source_revisions=1,actionmesh_inferences=1,new_skintokens_inferences=0,dense_transfers=0,skeleton_fits=0,typesafe_calls=0),gpu=dict(startup_to_agent_seconds=json.loads((BASE/'remote-job.json').read_text())['startup_seconds'],load_seconds=gpu['load_seconds'],inference_seconds=gpu['inference_seconds'],session_seconds=stop['session_seconds'],final_status=stop['status']),user_acceptance=None,hashes={n:sha(BASE/n) for n in ['protocol.json','source-review.json','source-coverage.json','input-provenance.json','run-record.json','gpu-stop.json','raw-motion-review.json','diagnostic.mp4','diagnostic.gif','source-comparison.mp4','source-comparison.gif']})
 (BASE/'workflow-review.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(dict(status=result['summary'],last_extent_ratio=float(extent[-1,1]/extent[0,1]),last_torso_gap_ratio=float(gap[-1]/gap[0]),last_edge_strain_p95=float(np.percentile(abs(np.log(np.maximum(ratio[-1],1e-8))),95)),gpu=result['gpu']),indent=2))
if __name__=='__main__':main()
