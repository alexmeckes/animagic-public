"""Review phase detections and side uncertainty without implying solved joints."""
import argparse
import json
import subprocess

import cv2
import numpy as np

from experiments.salvage_fall_reacquire import OUT, PHASES, ANGLES, BASELINE, VIEWS, video_path
from experiments.salvage_fall_anatomical import read_frames
from experiments.salvage_goofy_fall import dump, sha


def draw(image,rows,title,baseline=None):
    im=image.copy()
    for row in rows:
        p=tuple(np.clip(np.rint(row['pixel']),-10000,10000).astype(int))
        good=row.get('valid',True);part=row['part'];right=row.get('right',False)
        color=(45,220,55) if right else (0,180,255)
        if part!='hand':color=(235,185,100)
        if not good:color=(60,60,180)
        cv2.drawMarker(im,p,color,cv2.MARKER_CROSS if part!='hand' else cv2.MARKER_DIAMOND,12,2)
        label=('R?' if right else '?')+' '+part
        cv2.putText(im,label,(p[0]+8,p[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1,cv2.LINE_AA)
    if baseline is not None:
        p=tuple(np.rint(baseline).astype(int));cv2.drawMarker(im,p,(135,135,135),cv2.MARKER_TILTED_CROSS,15,2)
    cv2.rectangle(im,(0,0),(576,32),(25,25,25),-1)
    cv2.putText(im,title,(9,23),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
    cv2.rectangle(im,(0,520),(576,576),(25,25,25),-1)
    cv2.putText(im,'Green: linked to initial R seed | Amber: side unknown',(8,540),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(im,'Blue: arm region | Red: track rejected | Gray: old hand track',(8,562),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
    return im


def main(detections_only=False):
    detections=json.loads((OUT/'detections.json').read_text())
    protocol=json.loads((VIEWS/'protocol.json').read_text());times=protocol['source_times']
    videos=[read_frames(video_path(i)) for i in range(4)]
    old=np.load(BASELINE/'candidate.npz')['tracks']
    nodes=[] if detections_only else json.loads((OUT/'nodes.json').read_text())
    tracks={n['id']:np.load(OUT/'assembled'/(n['id']+'.npz')) for n in nodes}
    grids=[];frames_panels={}
    for t in range(41):
        panels=[];phase=min(PHASES,key=lambda p:(abs(p-t),-p))
        for i,a in enumerate(ANGLES):
            rows=[]
            if detections_only:
                if t in PHASES:rows=detections[str(a)][str(t)]
            else:
                for n in nodes:
                    if n['phase']!=phase or not n['id'].startswith(f'v{a}_'):continue
                    tr=tracks[n['id']];p=tr['points'][t]
                    if not np.isfinite(p).all():continue
                    rows.append(dict(n,pixel=p.tolist(),valid=bool(tr['mask'][t])))
            panels.append(draw(videos[i][t],rows,f'+{a} deg | {times[t]:.2f}s | seed {times[phase]:.2f}s',old[i,t]))
        frames_panels[t]=panels
        grids.append(np.concatenate([np.concatenate(panels[:2],axis=1),np.concatenate(panels[2:],axis=1)],axis=0))
    prefix='detections' if detections_only else 'tracks'
    for group,ts in [('early',PHASES[:4]),('late',PHASES[4:])]:
        sheet=np.concatenate([np.concatenate([cv2.resize(p,(384,384)) for p in frames_panels[t]],axis=1) for t in ts],axis=0)
        cv2.imwrite(str(OUT/f'{prefix}_{group}.jpg'),sheet)
    if detections_only:return
    indices=np.array(protocol['source_indices']);mapping=np.abs(np.arange(120)[:,None]-indices[None]).argmin(1)
    tmp=OUT/'preview_raw.mp4';out=OUT/'comparison.mp4'
    writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),24,(1152,1152));assert writer.isOpened()
    for t in mapping:writer.write(grids[t])
    writer.release()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(tmp),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True);tmp.unlink()
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(out),'-vf','setpts=2*PTS','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(OUT/'comparison_slow.mp4')],check=True)
    for t in [0,12,18,24,40]:cv2.imwrite(str(OUT/f'frame_{t:02d}.jpg'),grids[t])
    controls=json.loads((OUT/'controls.json').read_text());stats={}
    for part in ['hand','elbow','shoulder']:
        errors=[r['known_location_error_px'] for v in controls.values() for r in v['rows'] if r['part']==part]
        good=sum(e is not None and e<=28.8 for e in errors)
        stats[part]=dict(proposals=len(errors),within_28_8_px=good,precision=good/max(1,len(errors)))
    dump(OUT/'control_summary.json',stats)
    dump(OUT/'preview.json',dict(frame_map=mapping.tolist(),fps=24,frames=120,duration=5,
                                source_clock='Original source indices, nearest saved sample, not generated-container FPS.',
                                scope='Coarse region proposals/tracks, no joint or 3D skeleton recovery.',
                                hashes={str(p):sha(p) for p in [out,OUT/'comparison_slow.mp4',OUT/'tracks_early.jpg',OUT/'tracks_late.jpg',OUT/'nodes.json',OUT/'report.json']}))
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--detections-only',action='store_true');a=p.parse_args();main(a.detections_only)
