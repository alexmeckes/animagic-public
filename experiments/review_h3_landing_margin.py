"""Fixed landing padding comparison and local arm-correspondence diagnostic."""
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from h3_landing_margin import ROOT, OUT, BASE
from review_h3_fall import foreground, normalized, iou, encode


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert frames
    return fps, frames


def coverage(frames):
    margins = []
    for rgb in frames:
        m = foreground(rgb)
        y, x = np.where(m)
        h, w = m.shape
        margins.append(int(min(x.min(), w-1-x.max(), y.min(), h-1-y.max())))
    return dict(minimum_margin_px=min(margins), near_border_frames=[i for i, m in enumerate(margins) if m<=2],
                exact_border_frames=[i for i, m in enumerate(margins) if m==0], margins=margins)


def main():
    protocol = json.loads((OUT/'correspondence-protocol.json').read_text())
    independent = json.loads((OUT/'independent-labels.json').read_text())
    fps, frames = read_video(OUT/'generated.mp4')
    old_fps, old = read_video(BASE/'generated.mp4')
    assert fps==old_fps==24 and len(old)==len(frames)==124
    h, w = frames[0].shape[:2]
    names = protocol['landmarks']
    source_labels = json.loads((ROOT/'experiments/out/salvage_landmark_fall/annotations.json').read_text())['labels']
    source = {r['point']:r['uv'] for r in source_labels if r['frame']==53}
    uv = np.array([source[name] for name in names], dtype=np.float32)
    initial = (uv + [320.5, 180.5])*[w/1920, h/1080]-.5
    tracks = [initial.astype(np.float32)]
    valid = [np.ones(len(names), dtype=bool)]
    cycle_errors = [np.zeros(len(names))]
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    lk = dict(winSize=tuple(protocol['window']), maxLevel=protocol['pyramid_levels'],
              criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, protocol['iterations'], protocol['epsilon']))
    for t in range(1, len(frames)):
        previous = tracks[-1].reshape(-1, 1, 2)
        forward, sf, _ = cv2.calcOpticalFlowPyrLK(grays[t-1], grays[t], previous, None, **lk)
        backward, sb, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t-1], forward, None, **lk)
        error = np.linalg.norm(backward[:, 0]-previous[:, 0], axis=1)
        points = forward[:, 0]
        xy = np.rint(points).astype(int)
        inside = (xy[:, 0]>=2)&(xy[:, 0]<w-2)&(xy[:, 1]>=2)&(xy[:, 1]<h-2)
        m = foreground(frames[t])
        on_body = m[np.clip(xy[:, 1], 0, h-1), np.clip(xy[:, 0], 0, w-1)]>0
        step = sf[:, 0].astype(bool)&sb[:, 0].astype(bool)&inside&on_body&(error<=protocol['fb_threshold_px']*w/1360)
        tracks.append(points)
        valid.append(valid[-1]&step)
        cycle_errors.append(error)
    tracks, valid, cycle_errors = np.array(tracks), np.array(valid), np.array(cycle_errors)
    np.savez_compressed(OUT/'arm-tracks.npz', tracks=tracks, valid=valid, cycle_error=cycle_errors, names=names, fps=fps)
    checks = []
    for row in independent['labels']:
        t, name = row['frame'], row['point']
        j = names.index(name)
        error = float(np.linalg.norm(tracks[t, j]-row['uv']))
        tolerance = (12 if name.endswith('palm') else 16)*w/1360
        checks.append(dict(**row, track_uv=tracks[t, j].tolist(), error_px=error,
                           tolerance_px=tolerance, optical_flow_valid=bool(valid[t,j]),
                           within_tolerance=bool(error<=tolerance), passed=bool(valid[t,j] and error<=tolerance),
                           alignment_only=t==0))
    held = [r for r in checks if not r['alignment_only']]
    per_point = {}
    for j, name in enumerate(names):
        rows = [r for r in held if r['point']==name]
        failed = np.flatnonzero(~valid[:, j])
        per_point[name] = dict(valid_frames=int(valid[:, j].sum()), first_lost_frame=int(failed[0]) if len(failed) else None,
                               independent_passes=sum(r['passed'] for r in rows), independent_checks=len(rows),
                               maximum_error_px=max(r['error_px'] for r in rows))
    report = dict(fps=fps, frames=len(frames), resolution=[w,h],
        coverage_before=coverage(old), coverage_after=coverage(frames),
        correspondence=dict(independent_passes=sum(r['passed'] for r in held), independent_checks=len(held),
            all_available_points_pass=all(r['passed'] for r in held), per_point=per_point, checks=checks,
            limits='Source and independent landmarks are coarse anatomical proxies, not exact material points or true joint heads. Foreground/cycle success does not establish identity. Far shoulder and hidden legs absent, so no complete far-arm or whole-body qualification.'),
        late_hold_min_iou=float(min(iou(normalized(foreground(frames[98])), normalized(foreground(f))) for f in frames[98:])))
    (OUT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    comparison = cv2.VideoWriter(str(OUT/'comparison.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 420))
    tracking = cv2.VideoWriter(str(OUT/'arm-review.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (1000, 600))
    assert comparison.isOpened() and tracking.isOpened()
    sheets, arm_sheets = [], []
    for t, (before, after) in enumerate(zip(old, frames)):
        im = Image.new('RGB', (1280, 420), 'white')
        d = ImageDraw.Draw(im)
        d.text((12,8), f'BEFORE | original framing | {t/fps:.2f}s', fill='black')
        d.text((652,8), 'AFTER | padded input, same requested camera arc', fill='black')
        for x, rgb in [(0,before),(640,after)]:
            pic=Image.fromarray(rgb);pic.thumbnail((640,360));im.paste(pic,(x+(640-pic.width)//2,28))
        d.text((12,398),'Full output frames shown. Framing comparison is not proof of matching camera or geometry.',fill='black')
        comparison.write(cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR))
        # Fixed crop for inspection only; coverage is always measured on full frames.
        detail = Image.fromarray(after).crop((350,300,1050,750)).resize((840,540))
        canvas = Image.new('RGB',(1000,600),'white');canvas.paste(detail,(0,40));draw=ImageDraw.Draw(canvas)
        draw.text((10,8),f'ARM CHECK | frame {t} | dots: LK tracks, rings: independent coarse labels',fill='black')
        for j,name in enumerate(names):
            x,y=(tracks[t,j]-[350,300])*1.2+[0,40]
            color='cyan' if name.startswith('L_') else 'orange'
            draw.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='black')
            if not valid[t,j]:draw.line((x-6,y-6,x+6,y+6),fill='red',width=3)
            draw.text((850,70+j*50),name,fill=color,stroke_width=1,stroke_fill='black')
        for row in checks:
            if row['frame']!=t:continue
            x,y=(np.array(row['uv'])-[350,300])*1.2+[0,40]
            draw.ellipse((x-9,y-9,x+9,y+9),outline='lime' if row['passed'] else 'red',width=3)
        draw.text((10,580),'Fixed enlarged crop for checking identity; no new skeletal animation or measured 3D pose.',fill='black')
        tracking.write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
        if t in [0,40,80,123]:sheets.append(im.resize((960,315)));arm_sheets.append(canvas.resize((800,480)))
    comparison.release();tracking.release();encode(OUT/'comparison.avi');encode(OUT/'arm-review.avi')
    for name, items in [('comparison-sheet',sheets),('arm-sheet',arm_sheets)]:
        sheet=Image.new('RGB',(items[0].width,items[0].height*len(items)),'white')
        for i,im in enumerate(items):sheet.paste(im,(0,i*im.height))
        sheet.save(OUT/f'{name}.jpg')
    files=[Path(__file__),OUT/'generated.mp4',OUT/'result.json',OUT/'report.json',OUT/'arm-tracks.npz',
           OUT/'comparison.mp4',OUT/'arm-review.mp4',OUT/'comparison-sheet.jpg',OUT/'arm-sheet.jpg',
           OUT/'independent-labels.json',OUT/'correspondence-protocol.json']
    (OUT/'review-hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
    print(json.dumps(dict(before_border_frames=len(report['coverage_before']['near_border_frames']),
         after_border_frames=len(report['coverage_after']['near_border_frames']),minimum_after_margin=report['coverage_after']['minimum_margin_px'],
         independent_passes=report['correspondence']['independent_passes'], independent_checks=len(held),per_point=per_point),indent=2))


if __name__=='__main__':
    main()
