"""Side-by-side actual Godot renders of the frozen and corrected spider loops."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import subprocess, os
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk_v2/game-walk/clearance-body-stride')))
B=Path(os.environ.get('ANIMAGIC_SPIDER_BASELINE',str(P.parent/'smooth')))
out=P/'delivery/before-after'
out.mkdir(exist_ok=True)
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',20)
assert all((folder/f'engine-render/{i:04d}.png').is_file() for folder in (B,P) for i in range(165))
for i in range(165):
    canvas=Image.new('RGB',(1320,460),'#172638');draw=ImageDraw.Draw(canvas)
    draw.text((20,10),os.environ.get('ANIMAGIC_SPIDER_BEFORE_LABEL','BEFORE / fixed torso + overlapping legs'),fill='white',font=font)
    draw.text((680,10),os.environ.get('ANIMAGIC_SPIDER_AFTER_LABEL','AFTER / clearer stride + gentle body rhythm'),fill='white',font=font)
    for x,folder in [(0,B),(660,P)]:
        # Preserve aspect ratio while cropping matching header/footer areas.
        im=Image.open(folder/f'engine-render/{i:04d}.png').crop((0,90,1100,595)).resize((660,303))
        canvas.paste(im,(x,75))
    draw.text((20,420),'Actual Godot playback / same mesh and SkinTokens rig / assisted motion',fill='#bdcbdc',font=font)
    canvas.save(out/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','30','-i',str(out/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(P/'spider-before-after.mp4')],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(P/'spider-before-after.mp4'),'-filter_complex','fps=15,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/'spider-before-after.gif')],check=True)
print('Complete three-cycle before/after saved.')
