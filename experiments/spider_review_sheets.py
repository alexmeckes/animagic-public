"""Create review contact sheets without resizing aspect ratios."""
from pathlib import Path
import os,sys
from PIL import Image,ImageOps,ImageDraw,ImageFont
P=Path(os.environ.get('ANIMAGIC_SPIDER_CASE',str(Path(__file__).resolve().parents[1]/'experiments/out/spider_walk')))
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',17)
stage=sys.argv[1];O=P/stage
if stage=='input':
 files=sorted(O.glob('*.png'))
 for off in range(0,len(files),12):
  canvas=Image.new('RGB',(1200,930),(211,220,231));d=ImageDraw.Draw(canvas)
  for j,f in enumerate(files[off:off+12]):
   im=Image.open(f).convert('RGBA');bg=Image.new('RGBA',im.size,(211,220,231,255));im=Image.alpha_composite(bg,im).convert('RGB');canvas.paste(ImageOps.contain(im,(300,280)),((j%4)*300,(j//4)*310+25));d.text(((j%4)*300+8,(j//4)*310+3),f'{int(f.stem)/6:.2f}s',fill='black',font=font)
  canvas.save(P/f'clean-input-{off:02d}.jpg')
else:
 folder='aligned-render' if stage=='recovery' else 'render';files=sorted((O/f'{folder}-front').glob('*.png'))
 for off in range(0,len(files),8):
  canvas=Image.new('RGB',(1280,1120),(23,29,38));d=ImageDraw.Draw(canvas)
  for j,f in enumerate(files[off:off+8]):
   for side,view in enumerate(['front','back']):
    im=Image.open(O/f'{folder}-{view}'/f.name).convert('RGB');x=(j%2)*640+side*320;y=(j//2)*280;canvas.paste(ImageOps.contain(im,(320,255)),(x,y+25));d.text((x+5,y+3),f'{int(f.stem)/6:.2f}s {view}',fill='white',font=font)
  canvas.save(O/f'review-{off:02d}.jpg')
