"""Native 8fps source/surface review, with fixed source crop across the clip."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/raccoon_actionmesh'
views=json.loads((OUT/'view-review.json').read_text())['views'];assert len(views)==2
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',25)
small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
inputs=[Image.open(p).convert('RGBA') for p in sorted((OUT/'input').glob('*.png'))]
bounds=[im.getchannel('A').getbbox() for im in inputs];box=(max(0,min(b[0] for b in bounds)-40),max(0,min(b[1] for b in bounds)-40),min(inputs[0].width,max(b[2] for b in bounds)+40),min(inputs[0].height,max(b[3] for b in bounds)+40))
folder=OUT/'comparison-frames';folder.mkdir(exist_ok=False)
for i,source in enumerate(inputs):
 im=Image.new('RGB',(1440,510),(237,241,246));d=ImageDraw.Draw(im)
 for x,title in [(12,'SOURCE VIDEO'),(492,'ACTIONMESH / VIEW 1'),(972,'ACTIONMESH / VIEW 2')]:d.text((x,10),title,font=font,fill=(25,40,55))
 source=source.crop(box);bg=Image.new('RGBA',source.size,(205,215,228,255));source=Image.alpha_composite(bg,source).convert('RGB')
 for col,panel in enumerate([source]+[Image.open(OUT/f'render-{view}'/f'{i:04d}.png').convert('RGB') for view in views]):
  panel=ImageOps.contain(panel,(480,400));im.paste(panel,(col*480+(480-panel.width)//2,60+(400-panel.height)//2))
 d.text((12,472),f'{i/8:.3f}s | Native 8 fps | New surface, no bone rig | Raw recovery, no smoothing',font=small,fill=(25,40,55));im.save(folder/f'{i:04d}.png')
for fps,name in [(8,'comparison.mp4'),(4,'comparison-half-speed.mp4')]:
 subprocess.run(['ffmpeg','-y','-v','error','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],check=True)
subprocess.run(['ffmpeg','-y','-v','error','-i',str(OUT/'comparison.mp4'),'-filter_complex','fps=8,scale=1080:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/'comparison.gif')],check=True)
indices=[0,6,12,18,24,30];sheet=Image.new('RGB',(1440,510*len(indices)))
for row,i in enumerate(indices):sheet.paste(Image.open(folder/f'{i:04d}.png'),(0,row*510))
sheet.save(OUT/'contact-sheet.jpg',quality=92)
(OUT/'media-manifest.json').write_text(json.dumps(dict(frames=31,fps=8,half_speed_fps=4,views=views,source_crop=list(box),limits='One-shot truncated clip; GIF repeats for inspection, not a loop-ready action; no interpolation or skeletal retarget.'),indent=2)+'\n')
