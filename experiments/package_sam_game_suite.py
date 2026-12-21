"""Deliver a four-action overview and an isolated Godot transition preview."""
from pathlib import Path
import json,shutil,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'experiments/out/salvage_sam_game_suite';A=['walk','run','jump','use'];font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',24);lengths={a:len(np.load(O/a/'animation.npz')['R']) for a in A};folder=O/'overview-frames';folder.mkdir(exist_ok=True)
for i in range(240):
 frame=Image.new('RGB',(1280,784),'#202733');d=ImageDraw.Draw(frame)
 for n,a in enumerate(A):
  idx=i%(lengths[a]-1) if a in ['walk','run'] else min(i,lengths[a]-1);x=n%2*640;y=n//2*392;frame.paste(Image.open(O/a/'game_other'/f'{idx:04d}.png'),(x,y+32));d.text((x+12,y+3),a.capitalize()+(' / repeating cycle' if a in ['walk','run'] else ' / one shot'),font=font,fill='white')
 frame.save(folder/f'{i:04d}.png')
subprocess.run(['ffmpeg','-y','-v','error','-framerate','24','-i',str(folder/'%04d.png'),'-c:v','libx264','-pix_fmt','yuv420p',str(O/'suite-overview.mp4')],check=True)
project=O/'godot_preview';project.mkdir(exist_ok=True);shutil.copy2(O/'salvage-game-suite.glb',project/'salvage-game-suite.glb');shutil.copy2(ROOT/'experiments/sam_game_suite_player.gd',project/'review.gd');prop=json.loads((O/'use/transfer-audit.json').read_text())['prop'];(project/'prop.json').write_text(json.dumps(prop,indent=2)+'\n')
(project/'project.godot').write_text('config_version=5\n[application]\nconfig/name="Salvage game action test"\nrun/main_scene="res://main.tscn"\n[display]\nwindow/size/viewport_width=1280\nwindow/size/viewport_height=720\n[rendering]\nrenderer/rendering_method="gl_compatibility"\nrenderer/rendering_method.mobile="gl_compatibility"\n')
phase={}
for action in ['walk','run']:
 z=np.load(O/action/'animation.npz');P=z['position'][:-1];phase[action]=float(np.argmax(-(P[:,3,1]-P[:,0,1]))/len(P))
(project/'phase.json').write_text(json.dumps(phase,indent=2)+'\n')
(project/'main.tscn').write_text('[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://review.gd" id="1"]\n[node name="Review" type="Node3D"]\nscript = ExtResource("1")\n')
print('Overview and Godot project packaged. Runtime transition capture still required.')
