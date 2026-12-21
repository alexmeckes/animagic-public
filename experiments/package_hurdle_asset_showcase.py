"""Clearly distinguish AI video pixels from the actual exported morph asset."""
from pathlib import Path
import json,hashlib,shutil,subprocess
import cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/dog_actionmesh_hurdle_showcase';SOURCE=ROOT/'experiments/out/dog_actionmesh_hurdle_shape/source.mp4';BASE=ROOT/'experiments/out/dog_actionmesh_hurdle_landing_repair'
BG='#0c1322';CARD='#182436';WHITE='#edf3ff';GRAY='#a7b7ca';PINK='#ff79cc';TEAL='#59dfcf'
def font(size,bold=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
def fit(im,p,box):
 x,y,w,h=box;p=ImageOps.contain(p.convert('RGB'),(w,h),Image.Resampling.LANCZOS);im.paste(p,(x+(w-p.width)//2,y+(h-p.height)//2))
def frame(title,chapter,color):
 im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im);d.text((64,35),'ANIMAGIC  /  VIDEO TO 3D',font=font(23,True),fill=GRAY);d.text((64,87),title,font=font(57,True),fill=WHITE);d.rounded_rectangle((1560,45,1856,104),radius=15,fill=color);d.text((1580,60),chapter,font=font(25,True),fill=BG);d.line((64,183,1856,183),fill='#324254',width=2);return im,d
def main():
 reveal=OUT/'reveal-frames';comparison=OUT/'comparison-frames';reveal.mkdir(exist_ok=False);comparison.mkdir(exist_ok=False)
 cap=cv2.VideoCapture(str(SOURCE));source=[]
 while True:
  ok,bgr=cap.read()
  if not ok:break
  source.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
 cap.release();assert len(source)==121
 for i,src in enumerate(source):
  beauty=Image.open(OUT/'beauty'/f'{i:04}.png');wire=Image.open(OUT/'topology'/f'{i:04}.png')
  im,d=frame('Start with an AI-generated video','01 / AI VIDEO',PINK)
  d.rounded_rectangle((64,215,1334,967),radius=22,fill=CARD);fit(im,src,(80,231,1238,720));d.text((1390,270),'THE INPUT',font=font(26,True),fill=PINK);d.multiline_text((1390,335),'AI-generated\nvideo',font=font(53,True),fill=WHITE,spacing=9);d.multiline_text((1390,530),'One camera view\nMotion reference\nPixels, not geometry',font=font(28),fill=GRAY,spacing=22);d.text((64,1005),'Original AI-generated clip  /  5 seconds  /  Full source framing',font=font(25),fill=GRAY)
  d.line((64,1060,64+int(1792*(i+1)/121),1060),fill=PINK,width=4);im.save(reveal/f'{i:04}.png')
  im,d=frame('Turn that motion into a 3D asset','02 / 3D MESH',TEAL)
  d.text((64,214),'ORIGINAL TEXTURED MESH',font=font(25,True),fill=TEAL);d.text((1230,214),'ACTUAL TOPOLOGY  /  360° VIEW',font=font(24,True),fill=TEAL)
  d.rounded_rectangle((64,255,1186,955),radius=20,fill=CARD);fit(im,beauty,(74,265,1102,680));d.rounded_rectangle((1230,255,1856,739),radius=20,fill=CARD);fit(im,wire,(1240,265,606,464))
  d.multiline_text((1230,777),'40,000 triangles\nOriginal UV texture\nExported .GLB animation',font=font(29),fill=WHITE,spacing=15)
  d.text((64,1005),'Morph-target animation • No bone skeleton • Game-engine integration not yet tested',font=font(25),fill=GRAY);d.line((64,1060,64+int(1792*(i+1)/121),1060),fill=TEAL,width=4);im.save(reveal/f'{121+i:04}.png')
  im,d=frame('AI video → animated 3D mesh','SOURCE → ASSET',TEAL)
  d.text((64,214),'AI-GENERATED VIDEO  /  2D INPUT',font=font(27,True),fill=PINK);d.text((995,214),'ANIMATED 3D ASSET  /  ORIGINAL MESH',font=font(27,True),fill=TEAL)
  d.rounded_rectangle((64,258,925,925),radius=20,fill=CARD);d.rounded_rectangle((995,258,1856,925),radius=20,fill=CARD);fit(im,src,(74,268,841,647));fit(im,beauty,(1005,268,841,647));d.text((940,558),'→',font=font(38,True),fill=TEAL)
  d.text((64,950),'Generated frames from one viewpoint',font=font(25),fill=GRAY);d.text((995,950),'Textured geometry + animation stored in a GLB',font=font(25),fill=GRAY);d.text((64,1011),'Output: morph targets, no bone rig  •  GLB reimport verified  •  Game-engine integration not yet tested',font=font(24),fill=GRAY);im.save(comparison/f'{i:04}.png')
 for name,folder in [('ai-video-to-3d-reveal',reveal),('ai-video-vs-3d',comparison)]:
  subprocess.run(['ffmpeg','-v','error','-y','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/f'{name}.mp4')],check=True)
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(OUT/f'{name}.mp4'),'-filter_complex','fps=12,scale=1100:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'{name}.gif')],check=True)
  subprocess.run(['ffmpeg','-v','error','-i',str(OUT/f'{name}.mp4'),'-f','null','-'],check=True)
  probe=subprocess.run(['ffprobe','-v','error','-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(OUT/f'{name}.mp4')],check=True,capture_output=True,text=True);(OUT/f'{name}-media.json').write_text(probe.stdout)
 (OUT/'executed-scripts').mkdir(exist_ok=True)
 for name in ['render_hurdle_asset_showcase.py','package_hurdle_asset_showcase.py']:shutil.copy2(ROOT/'experiments'/name,OUT/'executed-scripts'/name)
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 (OUT/'presentation-review.json').write_text(json.dumps(dict(intent='Clearly show original AI footage followed by the actual textured animated mesh and real triangle topology.',source_sha256=sha(SOURCE),asset_sha256=sha(BASE/'dense/dog-dense-transfer.glb'),claims=dict(ai_video=True,animated_original_mesh=True,original_uv_texture=True,morph_targets=True,glb_export=True,bone_rig=False,game_engine_validation=False),playback='Source at native24fps; GLB evaluated at24fps using its existing linear morph interpolation. No new recovery or motion smoothing.',formats=dict(reveal='1920x1080,242frames,24fps,10.083s: full source then full asset',comparison='1920x1080,121frames,24fps,5.042s: synchronized source/asset'),notes=['Source world travel was removed upstream from recovered motion; no physical root-trajectory or contact claim.','Wire overlay is actual mesh edges on the imported GLB; camera orbits, geometry is not regenerated.','Not a bone-rig demonstration or a game-engine recording.'],hashes={p.name:sha(p) for p in OUT.glob('*.mp4')}),indent=2)+'\n')
if __name__=='__main__':main()
