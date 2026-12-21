"""Two synchronized columns: actual AI source and actual bone-driven dog."""
from pathlib import Path
import json, hashlib, subprocess, shutil
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_landing_rig'
FIT = OUT / 'delivery'
PREVIEW = FIT / 'preview'
SOURCE = ROOT / 'experiments/out/dog_actionmesh_hurdle_shape'

def font(n, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial' + (' Bold' if bold else '') + '.ttf', n)

def bone_overlay(frame, bones):
    overlay = Image.new('RGBA', frame.size)
    d = ImageDraw.Draw(overlay)
    by_name = {bone['name']: bone for bone in bones}
    for bone in bones:
        if bone['parent'] is None:
            continue
        # Actual parent/child joint centers form the hierarchy. Blender's display
        # tails on nonconnected generated bones are not anatomical child joints.
        a = tuple(by_name[bone['parent']]['endpoints'][0])
        b = tuple(bone['endpoints'][0])
        d.line([a, b], fill=(7, 25, 37, 220), width=8)
        d.line([a, b], fill=(67, 239, 218, 230), width=4)
        for x, y in [a, b]:
            d.ellipse((x-4, y-4, x+4, y+4), fill=(13, 35, 44, 245))
            d.ellipse((x-2, y-2, x+2, y+2), fill=(209, 255, 246, 255))
    return Image.alpha_composite(frame.convert('RGBA'), overlay).convert('RGB')

def movie(folder, path, fps):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', str(folder / '%04d.png'), '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], check=True)

def gif(path, fps=12):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-filter_complex', f'fps={fps},scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse', '-loop', '0', str(path.with_suffix('.gif'))], check=True)

def main():
    folder = OUT / 'comparison-frames'
    folder.mkdir(exist_ok=False)
    records = json.loads((SOURCE / 'image-space-trajectory.json').read_text())['records']
    times = [r['source_frame'] for r in records]
    centers = np.array([r['original_silhouette_center_xy'] for r in records])
    projections = json.loads((PREVIEW / 'skeleton-projections.json').read_text())
    cap = cv2.VideoCapture(str(SOURCE / 'source.mp4'))
    for i in range(121):
        ok, frame = cap.read()
        assert ok
        center = [float(np.interp(i, times, centers[:, j])) for j in range(2)]
        w, h = 724, 547
        matrix = np.array([[1, 0, center[0]-w/2], [0, 1, center[1]-h/2]], np.float32)
        crop = cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        left = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        right = bone_overlay(Image.open(PREVIEW / 'skin-quarter' / f'{i:04}.png'), projections['quarter'][str(i)])
        im = Image.new('RGB', (1440, 820), '#0d1522')
        d = ImageDraw.Draw(im)
        d.text((40, 24), 'AI video → rigged animation', font=font(30, True), fill='#f1f5fb')
        for x, title, sub, color in [(40, 'AI-GENERATED VIDEO', 'Source footage', '#ff79cc'), (750, 'BONE-DRIVEN 3D MESH', 'Original dog • SkinTokens rig', '#59dfcf')]:
            d.rectangle((x, 88, x+5, 151), fill=color)
            d.text((x+19, 86), title, font=font(31, True), fill=color)
            d.text((x+19, 128), sub, font=font(23), fill='#9cacbd')
        for x, panel in [(40, left), (750, right)]:
            panel = ImageOps.contain(panel, (650, 540), Image.Resampling.LANCZOS)
            im.paste(panel, (x+(650-panel.width)//2, 177+(540-panel.height)//2))
        d.text((40, 735), 'Tracked crop • Synchronized timing', font=font(22), fill='#9cacbd')
        d.text((750, 735), 'Cyan: actual animated skeleton (x-ray)', font=font(22), fill='#59dfcf')
        d.text((750, 775), '31 bones • Skinned GLB • No morph targets', font=font(21), fill='#9cacbd')
        im.save(folder / f'{i:04}.png')
    cap.release()
    movie(folder, OUT / 'ai-video-and-rigged-dog.mp4', 24)
    gif(OUT / 'ai-video-and-rigged-dog.mp4')
    # Keep an unobscured same-camera shape comparison available for judging fit loss.
    comparison = OUT / 'dense-vs-skeleton-frames'
    comparison.mkdir(exist_ok=False)
    for i in range(31):
        im = Image.new('RGB', (1440, 640), '#0d1522')
        d = ImageDraw.Draw(im)
        for x, label, name in [(20, 'REPAIRED MESH MOTION', 'dense'), (740, 'FITTED BONE ANIMATION', 'skin')]:
            d.text((x+10, 20), label, font=font(28, True), fill='#f1f5fb')
            panel = Image.open(PREVIEW / f'{name}-quarter' / f'{i*4:04}.png').resize((680, 514))
            im.paste(panel, (x, 80))
        d.text((30, 607), 'Same camera and native poses • Shape differences remain', font=font(20), fill='#9cacbd')
        im.save(comparison / f'{i:04}.png')
    movie(comparison, OUT / 'dense-vs-skeleton.mp4', 6)
    gif(OUT / 'dense-vs-skeleton.mp4', 6)
    for path in OUT.glob('*.mp4'):
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
    for name in ['fit_hurdle_existing_skeleton.py', 'fit_hurdle_existing_skeleton_converged.py', 'export_hurdle_existing_skeleton.py', 'validate_hurdle_skeleton.py', 'render_hurdle_skeleton_review.py', 'package_hurdle_skeleton.py']:
        shutil.copy2(ROOT / 'experiments' / name, OUT / 'executed-scripts' / name)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / 'presentation-review.json').write_text(json.dumps(dict(
        layout='Two synchronized columns, AI source and bone-driven skinned mesh with actual parent/child joint-center x-ray projection',
        source_sha256=sha(SOURCE / 'source.mp4'), asset_sha256=sha(FIT / 'dog-skintokens-hurdle.glb'),
        frames=121, fps=24, recovery_fps=6, morph_targets=0, bones=31,
        source_crop='Saved tracked center, fixed 724x547 crop, edge padding where necessary',
        limits='Fit approximation with failed surface fidelity gate; no game-ready or physical contact claim',
        hashes={p.name: sha(p) for p in OUT.glob('*') if p.suffix in ['.mp4', '.gif']}
    ), indent=2) + '\n')

if __name__ == '__main__': main()
