"""Three columns, known input above recovered geometry; preserve native timing."""
from pathlib import Path
import hashlib,json,subprocess
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_rotation_control'
CASES=['articulation','rotation','combined'];LABELS=['LIMB MOTION ONLY','TURN ONLY','LIMBS + TURN']
def font(n,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def main():
 for name in CASES:
  for view in ['side','opposite']:
   for start in [0,16]:
    im=Image.new('RGB',(1440,1280),'#121c2b');d=ImageDraw.Draw(im)
    for k,i in enumerate(range(start,min(31,start+16))):
     panel=Image.open(OUT/name/f'recovery-{view}'/f'{i:04d}.png');panel.thumbnail((355,285));x=k%4*360;y=k//4*320;im.paste(panel,(x+(360-panel.width)//2,y+28));d.text((x+5,y+4),f'{name} {i} / {i/6:.2f}s',font=font(18),fill='white')
    im.save(OUT/f'review-{name}-{view}-{start:02d}.jpg')
 frames=OUT/'comparison-frames';frames.mkdir(exist_ok=True)
 for i in range(31):
  im=Image.new('RGB',(1500,1040),'#101827');d=ImageDraw.Draw(im)
  d.text((28,18),'What breaks recovery: limb motion or turning?',font=font(30,True),fill='#f4f6fa')
  d.text((28,63),f'Known 3D controls • same dog, camera and initial mesh • {i/6:.2f} seconds',font=font(23),fill='#b3c2d5')
  for j,(name,label) in enumerate(zip(CASES,LABELS)):
   x=20+j*500;d.text((x+10,110),label,font=font(26,True),fill='#f4f6fa')
   a=Image.open(OUT/name/'input'/f'{i:04d}.png');panel=Image.new('RGBA',a.size,'#ced8e3');panel.alpha_composite(a);panel=ImageOps.contain(panel.convert('RGB'),(470,365));im.paste(panel,(x+(470-panel.width)//2,186+(365-panel.height)//2))
   d.text((x+10,157),'KNOWN INPUT',font=font(20,True),fill='#fbbf75')
   panel=ImageOps.contain(Image.open(OUT/name/'recovery-side'/f'{i:04d}.png'),(470,395));im.paste(panel,(x+(470-panel.width)//2,600+(395-panel.height)//2))
   d.text((x+10,568),'ACTIONMESH RECOVERY',font=font(20,True),fill='#71d8ef')
  d.text((28,1002),'Native 6 fps • Raw recovered surfaces, no rig fitting or shape repair • Repeats for review',font=font(21),fill='#b3c2d5')
  im.save(frames/f'{i:04d}.png')
 movie=OUT/'three-way-control.mp4';gif=movie.with_suffix('.gif')
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(frames/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-filter_complex','scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(gif)],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],check=True)
 Image.open(frames/'0024.png').save(OUT/'comparison-still.png')
 oracle_frames=OUT/'oracle-comparison-frames';oracle_frames.mkdir(exist_ok=True)
 for i in range(31):
  im=Image.new('RGB',(1440,790),'#101827');d=ImageDraw.Draw(im)
  d.text((30,22),'Diagnostic: separate the known turn from limb motion',font=font(29,True),fill='#f4f6fa')
  for j,(name,label) in enumerate([('combined','RECOVERED TOGETHER'),('factorized-oracle','KNOWN TURN + LIMB RECOVERY')]):
   x=30+j*715;d.text((x,89),label,font=font(25,True),fill='#71d8ef')
   panel=ImageOps.contain(Image.open(OUT/name/'recovery-side'/f'{i:04d}.png'),(660,550));im.paste(panel,(x+(660-panel.width)//2,140+(550-panel.height)//2))
  d.text((30,714),f'{i/6:.2f}s • Right uses exact reference rotation AND a separate no-turn input video.',font=font(23),fill='#fbbf75')
  d.text((30,755),'Oracle comparison only — automatic heading estimation and view normalization remain unsolved.',font=font(22),fill='#b3c2d5')
  im.save(oracle_frames/f'{i:04d}.png')
 oracle_movie=OUT/'factorization-oracle.mp4'
 subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(oracle_frames/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(oracle_movie)],check=True)
 subprocess.run(['ffmpeg','-v','error','-y','-i',str(oracle_movie),'-filter_complex','scale=1100:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(oracle_movie.with_suffix('.gif'))],check=True)
 subprocess.run(['ffmpeg','-v','error','-i',str(oracle_movie),'-f','null','-'],check=True)
 (OUT/'presentation-review.json').write_text(json.dumps(dict(layout='Three paired columns: known rendered input above raw recovery',frames=31,fps=6,no_temporal_interpolation=True,representations='Known original-mesh LBS/rigid input, ActionMesh morph surface recovery; no new skeletal asset',limits='One-shot diagnostic repeats; display centering and independent input/recovery framing; not exact image-overlay comparison',oracle_limits='Uses exact ground-truth yaw and independent no-turn source; not an automatic combined-video recovery',hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [movie,gif,OUT/'comparison-still.png',oracle_movie,oracle_movie.with_suffix('.gif')]}),indent=2)+'\n')
if __name__=='__main__':main()
