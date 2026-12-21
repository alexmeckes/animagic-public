"""Native-frame review sheets for each stage, independent of final packaging."""
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/out/dog_actionmesh_jump';tag=sys.argv[1];folder,views={'raw':(BASE,['render-x','render-minus_x']),'dense':(BASE/'dense',['candidate-side','candidate-opposite']),'skeletal':(BASE/'skeletal/fit',['skeletal-front_left','skeletal-front_right'])}[tag];font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
for chunk in range(3):
 ids=list(range(chunk*11,min(31,(chunk+1)*11)));im=Image.new('RGB',(1440,260*((len(ids)+2)//3)),(237,241,246));d=ImageDraw.Draw(im)
 for j,i in enumerate(ids):
  x=j%3*480;y=j//3*260;d.text((x+6,y+4),f'{i}: {i/6:.3f}s / {tag}',font=font,fill='black')
  for c,view in enumerate(views):im.paste(Image.open(folder/view/f'{i:04d}.png').resize((240,200)),(x+c*240,y+30))
 im.save(BASE/f'{tag}-review-{chunk}.jpg',quality=94)
