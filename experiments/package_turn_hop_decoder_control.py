"""Labeled static controls, separating decoder precision from extraction."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control'
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
def place(im,p,box):
 p=Image.open(p).convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
def main():
 for view in ['x','minus_x','quarter']:
  for kind,methods,labels in [('precision',['flash16','standard16','standard32'],['ORIGINAL: FLASH / FP16','STANDARD / FP16','STANDARD / FP32']),('extraction',['adaptive127','dense127','uniform127'],['ADAPTIVE GRID / FP32','UNIFORM DMC: DOMAIN BOX','UNIFORM MARCHING CUBES'])]:
   w=(len(methods)+1)*450;im=Image.new('RGB',(w,970),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,w,105),fill='#14283b')
   d.text((20,16),'Same saved shapes: '+('decoder + precision control' if kind=='precision' else 'surface extraction control'),font=font(32,True),fill='white')
   d.text((20,64),('Production extraction, depth 9' if kind=='precision' else 'Matched coarse 127 x 127 x 127 grid')+f' | fixed {view} camera | frame 17 / 2.83 s',font=font(22),fill='#c0d3e6')
   for row,pose in enumerate(['temporal','direct']):
    y=120+row*390;d.text((18,y),('FAILED TEMPORAL PREDICTION' if pose=='temporal' else 'CLEAN SINGLE-IMAGE CONTROL'),font=font(25,True),fill='#14283b')
    paths=[P/'input/source.png']+[P/f'render-{view}/{m}-{pose}.png' for m in methods]
    for col,(label,path) in enumerate(zip(['AI VIDEO']+labels,paths)):
     x=450*col;d.text((x+14,y+42),label,font=font(21,True),fill='#14283b');place(im,path,(x+5,y+75,440,300))
   d.text((20,915),'Static diagnostic meshes; no new motion, skeleton, fitting or game export.',font=font(23),fill='#6b4e2d')
   d.text((20,944),'Independent shape orientations are inferred; the review camera is not a calibrated source camera.',font=font(18),fill='#476078')
   im.save(P/f'review-{kind}-{view}.jpg',quality=95)
if __name__=='__main__':main()
