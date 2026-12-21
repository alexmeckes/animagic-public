"""Time-matched source, endorsed recovery and original textured mesh views."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_shape_transfer';SRC=ROOT/'experiments/out/dog_actionmesh_hurdle_shape'
def main():
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
 for view,sourceview in [('side','x'),('opposite','minus_x'),('quarter','quarter')]:
  folder=OUT/f'comparison-{view}-frames';folder.mkdir(exist_ok=True)
  for i in range(31):
   im=Image.new('RGB',(1500,600),'#eaf0f7');d=ImageDraw.Draw(im);src=Image.open(SRC/'input'/f'{i:04}.png').convert('RGBA');bg=Image.new('RGBA',src.size,'#dce3eb');bg.alpha_composite(src)
   panels=[bg.convert('RGB'),Image.open(SRC/'shape'/f'render-{sourceview}'/f'{i:04}.png'),Image.open(OUT/'dense'/f'candidate-{view}'/f'{i:04}.png')]
   for k,(p,label) in enumerate(zip(panels,['SOURCE (centered)','SHAPE-PRESERVED RECOVERY','ORIGINAL MESH + MATERIALS'])):
    d.text((k*500+10,16),label,font=font,fill='#192d41');p=ImageOps.contain(p,(490,490));im.paste(p,(k*500+(500-p.width)//2,55+(490-p.height)//2))
   d.text((12,555),f'{i/6:.3f}s | {view} view | Original mesh uses morph targets, no bone rig | 31 recovered poses at 6 fps',font=small,fill='#192d41');im.save(folder/f'{i:04}.png')
  subprocess.run(['ffmpeg','-v','error','-y','-framerate','6','-i',str(folder/'%04d.png'),'-vf','fps=24','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(OUT/f'comparison-{view}.mp4')],check=True)
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'comparison-{view}.mp4'),'-filter_complex','fps=6,scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'comparison-{view}.gif')],check=True)
  for start,end in [(0,8),(8,16),(16,24),(24,31)]:
   sheet=Image.new('RGB',(1500,235*(end-start)),'#eaf0f7')
   for row,i in enumerate(range(start,end)):
    orig=Image.open(folder/f'{i:04}.png')
    for k in range(3):
     panel=ImageOps.contain(orig.crop((500*k,55,500*k+500,545)),(450,210));sheet.paste(panel,(500*k+(500-panel.width)//2,row*235+22))
    ImageDraw.Draw(sheet).text((8,row*235+3),f'Frame {i}, {i/6:.3f}s | source / recovery / original mesh',font=small,fill='black')
   sheet.save(OUT/f'all-poses-{view}-{start:02}.jpg',quality=95)
  subprocess.run(['ffmpeg','-v','error','-i',str(OUT/f'comparison-{view}.mp4'),'-f','null','-'],check=True)
 (OUT/'media-audit.json').write_text(json.dumps(dict(native_frames=31,native_fps=6,mp4_fps=24,mp4_note='Native frames repeated, no smoothing/interpolation in preview. GLB uses linear morph interpolation.',gif_note='One-shot repeats for review; not a qualified loop.',views=['side','opposite','quarter'],panels='Identical source times; each model framed independently with fixed camera per clip.',videos_decoded_without_errors=True),indent=2)+'\n')
if __name__=='__main__':main()
