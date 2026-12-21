"""Package three independently selected static clips; freeze pre-inference evidence."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/out/sam_calibration'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    assert not (OUT/'protocol.json').exists(), 'Preserve frozen inputs'
    montage = Image.new('RGB',(960,870),(235,235,238))
    draw = ImageDraw.Draw(montage)
    for row, label in enumerate(['standing','reaching','prone']):
        folder = OUT/label; folder.mkdir(exist_ok=True)
        rgba = Image.open(OUT/(label+'.png')).convert('RGBA')
        yy,xx = np.where(np.array(rgba)[...,3]>128)
        box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
        assert min(box[:2])>0 and box[2]<960 and box[3]<540
        for col, suffix in enumerate(['','-orthogonal']):
            foreground = Image.open(OUT/(label+suffix+'.png')).convert('RGBA')
            rgb = Image.new('RGBA',foreground.size,(230,230,233,255));rgb.alpha_composite(foreground)
            rgb = rgb.convert('RGB')
            if col == 0:
                rgb.save(folder/'input.png')
            montage.paste(rgb.resize((480,270)),(col*480,row*290+20))
            draw.text((col*480+8,row*290+4),label+(' / source camera' if col==0 else ' / orthogonal truth'),fill='black')
        subprocess.run(['ffmpeg','-y','-v','error','-loop','1','-framerate','24','-i',str(folder/'input.png'),'-frames:v','16','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',str(folder/'input.mp4')],check=True)
        save(folder/'input.json',dict(source=str((folder/'input.png').relative_to(ROOT)),sha256=sha(folder/'input.mp4'),fps=24.0,frames=16,subject_prompt=dict(frame=0,box_xyxy=box,provenance='Exact render alpha bounding box used only to select the subject; no poses, masks or camera supplied to body inference.')))
    montage.save(OUT/'input-review.jpg')
    paths=[OUT/'truth.npz',OUT/'camera.json',OUT/'render-audit.json',ROOT/'experiments/run_sam_body4d_gpu.py',ROOT/'experiments/render_sam_calibration.py',Path(__file__)]
    paths += [OUT/label/'input.mp4' for label in ['standing','reaching','prone']]
    save(OUT/'protocol.json',dict(direction='Novel-motion video reconstruction diagnostic supporting the unchanged Salvage fall.', hypothesis='Known camera conversion removes coordinate-frame tilt; residual segment orientation error on exact rendered poses identifies reconstruction limitations.', budget='One frozen clip per pose, 16 static repeats at 24 FPS, full existing SAM-Body4D route. Up to 45 minutes GPU time including startup; stop before handoff. No sweep or automatic fall retry.', inputs='Same Salvage mesh, original materials and binding; known static standing, explicit forward reach, prone. Exact 30-degree camera shared across all poses; orthogonal renders are review only.', observed=['Exact camera/intrinsics, posed rig joint centers and surface geometry; Blender camera projection and inverse-transform roundtrip'], inferred=['MHR to Salvage semantic joint correspondence; different body proportions prevent exact cross-topology mesh error claims'], unknown=['AI-video true depth, dynamic fall recovery, floor/contact recovery, target adaptation, skin quality and generalization'], metrics='Raw and world-converted torso/limb direction errors; source-plane versus depth disagreement; optional global rotation fit is diagnostic only, never applied to output. Fixed semantic mapping and no per-pose correspondence fitting. Static drift and camera focal error retained.', rejection='A technical pass cannot approve animation. Large residual articulated error after diagnostic rigid alignment rules out a global camera rotation as the sole fix.', gpu_services=['SAM3','Diffusion-VAS enabled with actual calls recorded','SAM3DBody MHR','MoGe2 focal estimator'], skintokens_ran=False,target_transfer_ran=False, hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}))


if __name__=='__main__':
    main()
