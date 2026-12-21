from pathlib import Path
from PIL import Image,ImageDraw
from package_turn_hop_soft_latent import font,place
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_spatial_guidance';B=R/'experiments/out/dog_turn_hop_stage1_overlap'
for view in ['x','minus_x','quarter']:
 im=Image.new('RGB',(1800,1370),'#e7edf4');d=ImageDraw.Draw(im)
 d.rectangle((0,0,1800,105),fill='#14283b');d.text((20,10),'Direct guidance of the predicted shapes',font=font(32,True),fill='white')
 d.text((20,56),'Same source. Fixed review camera. Targets are inferred 3D priors; hidden anatomy and world heading are uncertain.',font=font(23),fill='#c0d3e6')
 for row,i in enumerate([16,17,18,19]):
  y=110+row*300
  for col,(label,path) in enumerate([('AI VIDEO',P/f'input/{i:04d}.png'),('BASELINE SHAPE',B/f'render-independent-{view}/{i:04d}.png'),('ALIGNED SHAPE TARGET',P/f'render-target-{view}/{i:04d}.png'),('REFINED SHAPE',P/f'render-independent-{view}/{i:04d}.png')]):
   x=col*450;d.text((x+8,y+4),label,font=font(22,True),fill='#142d46');place(im,Image.open(path),(x+4,y+36,442,248))
  d.text((8,y+280),f'frame{i} / {i/6:.2f}s | {view}',font=font(17),fill='#476078')
 d.text((20,1330),'Independent meshes, not an animation or skeleton. Inspect these before the optional mesh-tracking test.',font=font(22),fill='#6b4e2d')
 im.save(P/f'shape-review-{view}.jpg',quality=95)
