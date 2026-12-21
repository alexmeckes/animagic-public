"""Save the rejected turning-hop recovery without presenting it as a rig."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/dog_actionmesh_turn_hop'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf', size)


def main():
    v = np.load(OUT / 'output/deformations_vertices.npy')
    f = np.load(OUT / 'output/deformations_faces.npy')
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(v[:, edges[:, 0]] - v[:, edges[:, 1]], axis=-1)
    valid = lengths[0] > 1e-6
    ratio = lengths[:, valid] / lengths[0, valid]
    rows = [dict(frame=i, seconds=i/6, edge_ratio_median=float(np.median(r)), edge_ratio_p95=float(np.percentile(r, 95)), fraction_edges_over_2x=float(np.mean(r > 2)), absolute_log_ratio_p95=float(np.percentile(np.abs(np.log(np.maximum(r, 1e-12))), 95))) for i, r in enumerate(ratio)]
    review = dict(
        status='rejected_before_transfer', reviewer='Codex',
        representation='Raw ActionMesh fixed-topology surface animation; no skin or skeleton',
        reviewed_views=['x', 'minus_x'], reviewed_frames=list(range(31)), recovery_fps=6,
        observations=['Opening and crouch remain recognizable.', 'Major stretching and self-crossing surfaces become visible around frames 17–18 (2.83–3.00s), worsening through the held ending.', 'The failure occurs in native recovery before dense original-mesh transfer or skeletal fitting.'],
        decision='Stop this trial at recovery; do not fit the original skeleton to this target.',
        unproven_hypothesis='Large heading change and newly visible surfaces may disrupt correspondence; this run does not isolate the cause.',
        source_deviation='Generated heading change is substantially larger than the requested 45 degrees; no calibrated 3D angle claim.',
        measurement_definition='Unique topology-edge length ratios against frame zero, excluding reference edges <=1e-6. Descriptive diagnostics, not universal acceptance thresholds or semantic body-region measures.',
        edges_used=int(valid.sum()), per_frame=rows,
        hashes={name: sha(OUT / name) for name in ['source.mp4', 'output/deformations_vertices.npy', 'output/deformations_faces.npy', 'dog-actionmesh.glb']},
        skipped=['shape repair', 'dense transfer', 'early rig fit', 'full skeletal fit', 'skeletal export', 'engine playback'],
        gpu_stop=json.loads((OUT / 'gpu-stop.json').read_text()), user_acceptance=None,
    )
    (OUT / 'raw-motion-review.json').write_text(json.dumps(review, indent=2) + '\n')

    trajectory = json.loads((OUT / 'image-space-trajectory.json').read_text())['records']
    centers = np.array([r['original_silhouette_center_xy'] for r in trajectory])
    times = [r['source_frame'] for r in trajectory]
    cap = cv2.VideoCapture(str(OUT / 'source.mp4'))
    frames = OUT / 'comparison-frames'
    frames.mkdir(exist_ok=True)
    for i in range(121):
        ok, frame = cap.read()
        assert ok
        center = [float(np.interp(i, times, centers[:, j])) for j in range(2)]
        w, h = 1156, 917
        matrix = np.array([[1, 0, center[0]-w/2], [0, 1, center[1]-h/2]], np.float32)
        crop = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        left = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        right = Image.open(OUT / 'render-x' / f'{i//4:04d}.png')
        im = Image.new('RGB', (1440, 820), '#101827')
        d = ImageDraw.Draw(im)
        d.text((35, 22), 'Hard animation test: turning hop', font=font(32, True), fill='#f1f5fb')
        for x, title, sub, color in [(35, 'AI-GENERATED VIDEO', 'Fresh source • same dog', '#ff92d0'), (750, 'RAW 3D RECOVERY', 'ActionMesh surface • no skeleton', '#78d9ef')]:
            d.text((x, 90), title, font=font(28, True), fill=color)
            d.text((x, 132), sub, font=font(23), fill='#b7c5d7')
        for x, panel in [(35, left), (750, right)]:
            panel = ImageOps.contain(panel, (655, 540), Image.Resampling.LANCZOS)
            im.paste(panel, (x+(655-panel.width)//2, 178+(540-panel.height)//2))
        d.text((35, 728), f'{i/24:.2f}s • Tracked crop • Source: 24 fps', font=font(22), fill='#b7c5d7')
        d.text((750, 728), 'Native 6 fps poses held between samples', font=font(22), fill='#b7c5d7')
        d.text((35, 775), 'REJECTED AT RECOVERY — turn breaks the surface; transfer and rig fitting stopped', font=font(24, True), fill='#ffab91')
        im.save(frames / f'{i:04d}.png')
    cap.release()
    video = OUT / 'ai-video-vs-raw-recovery.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-i', str(frames/'%04d.png'), '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-filter_complex', 'fps=12,scale=1000:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse', '-loop', '0', str(video.with_suffix('.gif'))], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'null', '-'], check=True)
    shutil.copy2(frames/'0080.png', OUT/'comparison-still.png')
    presentation = dict(frames=121, display_fps=24, source_fps=24, recovery_fps=6, mapping='Source frame i, native recovery floor(i/4); no recovered motion interpolation', crop='Fixed 1156x917 source crop follows saved silhouette center; no per-frame scaling', source_world_translation='Removed during conditioning; not restored in recovery; no calibrated root travel or contact claim', looping='One-shot action; GIF repeats for review, not a seamless game loop', hashes={p.name: sha(p) for p in [video, video.with_suffix('.gif'), OUT/'comparison-still.png']})
    (OUT/'presentation-review.json').write_text(json.dumps(presentation, indent=2)+'\n')
    record = json.loads((OUT/'workflow-review.json').read_text())
    record.update(status='rejected_at_recovery', motion=dict(status='failed', report='raw-motion-review.json', report_sha256=sha(OUT/'raw-motion-review.json')), deformation='Raw recovery visibly fails; original mesh skin not evaluated', engine='not_run_upstream_failure', visual=dict(status='rejected', reviewer='Codex', representation='Raw morph surface; no rig', source_and_recovery='presentation-review.json'), early_rig_feasibility='not_run_upstream_failure', actual_representations=dict(raw='morph surface', dense_transfer=None, skeletal_delivery=None), gpu='EXITED', user_acceptance=None)
    (OUT/'workflow-review.json').write_text(json.dumps(record, indent=2)+'\n')
    shutil.copy2(Path(__file__), OUT/'executed-scripts'/Path(__file__).name)
    print(json.dumps({'status': review['status'], 'frames': {i: rows[i] for i in [0, 15, 17, 18, 20, 30]}, 'video': str(video)}, indent=2))


if __name__ == '__main__':
    main()
