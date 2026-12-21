"""Pose-focused before/after: same centered source, old and tighter-crop recovery."""
from pathlib import Path
import json
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.compare_hurdle_centering import measure
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_centered'
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_foreground'

def main():
    metrics = dict(baseline=measure(BASE), candidate=measure(OUT),
                   scope='Own-rest mesh descriptors, not a pre-jump pose acceptance gate.')
    (OUT / 'deformation-comparison.json').write_text(json.dumps(metrics, indent=2)+'\n')
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',23)
    small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
    for view,suffix in [('x',''),('minus_x','-opposite')]:
        folder=OUT/f'comparison-frames{suffix}';folder.mkdir(exist_ok=True)
        for i in range(31):
            image=Image.new('RGB',(1500,640),'#eaf0f7');draw=ImageDraw.Draw(image)
            source=Image.open(OUT/'input'/f'{i:04}.png').convert('RGBA')
            panel=Image.new('RGBA',source.size,'#dce3eb');panel.alpha_composite(source)
            panels=[panel.convert('RGB'),Image.open(BASE/f'render-{view}'/f'{i:04}.png'),Image.open(OUT/f'render-{view}'/f'{i:04}.png')]
            for k,(panel,label) in enumerate(zip(panels,['SOURCE POSE (centered)','BEFORE: missed crouch','TEST: tighter shared crop'])):
                draw.text((k*500+12,15),label,fill='#192d41',font=font)
                panel=ImageOps.contain(panel,(490,490));image.paste(panel,(k*500+(500-panel.width)//2,65+(490-panel.height)//2))
            draw.text((12,574),f'{i/6:.3f}s | Same source timestamps; 31 poses at6fps | Raw recovered surfaces, no rig or smoothing',font=small,fill='#192d41')
            draw.text((12,607),'Global travel removed in both runs. Fixed per-run cameras; compare leg folding, chest compression and paw shape.',font=small,fill='#192d41')
            image.save(folder/f'{i:04}.png')
        subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-vf','fps=24','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison{suffix}.mp4')],check=True)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'comparison{suffix}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'comparison{suffix}.gif')],check=True)
        # All five native pre-jump poses, without cherry-picking the best one.
        sheet=Image.new('RGB',(1500,5*530),'#eaf0f7')
        for row,i in enumerate(range(7,12)):
            frame=Image.open(folder/f'{i:04}.png')
            sheet.paste(frame.crop((0,0,1500,560)).resize((1500,495)),(0,row*530))
            ImageDraw.Draw(sheet).text((12,row*530+502),f'Frame {i} / {i/6:.3f}s',font=small,fill='black')
        sheet.save(OUT/f'prejump-comparison{suffix}.jpg',quality=95)
    print(json.dumps({k:v['final'] for k,v in metrics.items() if isinstance(v,dict)},indent=2))

if __name__=='__main__': main()
