"""Source/known/encoded preflight or AI source/baseline/adapter comparisons."""
from pathlib import Path
import sys,json
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
def place(im,p,box):
 p=Image.open(p).convert('RGBA');p.thumbnail(box[2:],Image.Resampling.LANCZOS);im.paste(p,(box[0]+(box[2]-p.width)//2,box[1]+(box[3]-p.height)//2),p)
def main():
 pre='--preflight' in sys.argv;pr=json.loads((P/'protocol.json').read_text());groups=[pr['preflight_frames']] if pre else [pr['ai_new_frames'][:4],pr['ai_new_frames'][4:]]
 for view in ['x','minus_x','quarter']:
  for frames in groups:
   im=Image.new('RGB',(1500,120+len(frames)*300+55),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1500,105),fill='#14283b')
   d.text((20,14),'Paired-motion training preflight' if pre else 'AI hop: Stage I predictor adapter',font=font(34,True),fill='white')
   d.text((20,62),('Fixed material points; corrected grid coordinates; frozen encoder/decoder' if pre else 'Original weights frozen; learned small attention/output adapters')+f' | {view}',font=font(23),fill='#c0d3e6')
   for row,i in enumerate(frames):
    y=120+row*300
    if pre:labels=['KNOWN RENDER','KNOWN GEOMETRY','ENCODED + DECODED'];paths=[P/f'input/side/{i:04d}.png',P/f'render-truth-{view}/{i:04d}.png',P/f'render-preflight-{view}/{i:04d}.png']
    else:labels=['AI VIDEO','FROZEN BASELINE','TRAINED ADAPTER'];paths=[P/f'input/ai/{i:04d}.png',B/f'render-independent-{view}/{i:04d}.png',P/f'render-candidate-{view}/{i:04d}.png']
    for col,(label,path) in enumerate(zip(labels,paths)):
     x=col*500;d.text((x+10,y),label,font=font(24,True),fill='#14283b');place(im,path,(x+5,y+35,490,235))
    d.text((12,y+272),f'frame {i:02d} / {i/6:.2f} s',font=font(19),fill='#476078')
   d.text((20,im.height-42),'Independent diagnostic shapes; no tracking, new skeleton or game export.',font=font(23),fill='#6b4e2d')
   im.save(P/f"review-{'preflight' if pre else 'candidate'}-{view}-{frames[0]:02d}.jpg",quality=95)
if __name__=='__main__':main()
