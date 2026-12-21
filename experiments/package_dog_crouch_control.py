"""Clearly separate synthetic solver controls from the original AI-hop replay."""
from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/dog_crouch_control';BASE=ROOT/'experiments/out/dog_skintokens_calibration/hop/orientation'
HOP=OUT/'hop_elbow_bounds/orientation'


def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)


def sequence(tag,columns,title,subtitle,footer,view,bones=None):
    width=600*len(columns);folder=OUT/f'{tag}-{view}-frames';folder.mkdir(exist_ok=False)
    for i in range(5):
        canvas=Image.new('RGB',(width,720),'#e7edf4');d=ImageDraw.Draw(canvas)
        d.rectangle((0,0,width,98),fill='#152a3e')
        d.text((24,14),title,font=font(34,True),fill='white')
        d.text((24,59),subtitle,font=font(25),fill='#c5d7e9')
        for k,(label,detail,path,offset) in enumerate(columns):
            x=k*600;d.text((x+20,120),label,font=font(28,True),fill='#152a3e')
            d.text((x+20,158),detail,font=font(23),fill='#36536c')
            im=Image.open(path/f'{i+offset:04d}.png').convert('RGBA')
            if bones is not None and k==len(columns)-1:
                dr=ImageDraw.Draw(im);lookup={b['name']:b for b in bones[view][str(i+offset)]}
                for b in lookup.values():
                    point=b['endpoints'][0]
                    if b['parent']:
                        other=lookup[b['parent']]['endpoints'][0]
                        dr.line((*point,*other),fill='#102638',width=8);dr.line((*point,*other),fill='#4af0ec',width=4)
                    x0,y0=point;dr.ellipse((x0-4,y0-4,x0+4,y0+4),fill='#ffdb64')
            im.thumbnail((590,460),Image.Resampling.LANCZOS)
            canvas.paste(im,(x+(600-im.width)//2,202+(460-im.height)//2),im)
        d.text((24,665),footer,font=font(23),fill='#18354d');canvas.save(folder/f'{i:04d}.png')
    for suffix,fps in [('',6),('-slow',2)]:
        movie=OUT/f'{tag}-{view}{suffix}.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-framerate',str(fps),'-i',str(folder/'%04d.png'),'-frames:v','5',
                        '-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(movie)],check=True)
        if suffix:
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-filter_complex',
                 'scale=1400:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(OUT/f'{tag}-{view}-slow.gif')],check=True)
    # Five complete image rows; no cropping or changed per-variant framing.
    sheet=Image.new('RGB',(width,5*300),'#e7edf4')
    for i in range(5):
        row=Image.open(folder/f'{i:04d}.png');row.thumbnail((width,300),Image.Resampling.LANCZOS)
        sheet.paste(row,((width-row.width)//2,i*300))
    sheet.save(OUT/f'{tag}-{view}-review.jpg',quality=95)


for view in ['source','quarter','opposite']:
    columns=[('KNOWN CROUCH','Synthetic ground truth',OUT/'truth'/f'render-{view}',0),
             ('ORIGINAL FITTER','Original elbow limits',OUT/'original_bounds'/f'render-{view}',0),
             ('ELBOW RANGE FIX','Same nine marker locations',OUT/'front_elbow_bounds'/f'render-{view}',0),
             ('+ SIX LIMB POINTS','Adds elbow / knee / hock pixels',OUT/'limb_observations'/f'render-{view}',0)]
    sequence('control',columns,'Known-pose test: can the fitter recover this crouch?',
             'Same 31-bone SkinTokens rig and calibrated skin. Exact synthetic marker inputs; this is NOT AI-video reconstruction.',
             'Five control samples | native and 3x-slow versions | repeating diagnostic, not a qualified loop',view)
    columns=[('AI VIDEO','Original turning-hop source',BASE/'source_frames',15),
             ('BEFORE','Calibrated skin; old elbow range',BASE/f'render-{view}',15),
             ('ELBOW RANGE FIX','Same rig, skin and source evidence',HOP/f'render-{view}',15)]
    for overlay in [False,True]:
        sequence('hop-bones' if overlay else 'hop',columns,'Original hop: isolated elbow-range correction',
             'Only the two front-elbow limits change. No added source landmarks, new rig or GPU run.',
             'Frames15-19 only | still a rejected landing diagnostic'+(' | actual exported rig X-ray overlay' if overlay else ''),view,
             json.loads((HOP/'skeleton-projections.json').read_text()) if overlay else None)
print('Packaged separate control and AI-hop comparisons.')
