"""Before/after actual-export comparison, with a separate driving-rig overlay."""
from pathlib import Path
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/dog_skintokens_calibration'
BASE=ROOT/'experiments/out/dog_turn_hop_structure/orientation'
CAND=OUT/'hop/orientation'


def font(size,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)


bones=json.loads((CAND/'skeleton-projections.json').read_text())
for view in ['source','quarter','opposite']:
    for overlay in [False,True]:
        tag=view+('-bones' if overlay else '')
        folder=OUT/f'comparison-{tag}-frames';folder.mkdir(exist_ok=False)
        for frame in range(15,20):
            canvas=Image.new('RGB',(1800,720),'#e7edf4');d=ImageDraw.Draw(canvas)
            d.rectangle((0,0,1800,98),fill='#152a3e')
            d.text((24,15),'Same SkinTokens rig: before and after calibration',font=font(34,True),fill='white')
            d.text((24,61),'Static skin-weight calibration, then the same hop fitting policy. Five-pose diagnostic.',font=font(25),fill='#c5d7e9')
            labels=[('AI VIDEO','Original source'),('BEFORE','Existing SkinTokens rig + skin'),
                    ('AFTER CALIBRATION','Same 31 bones; calibrated skin + refit')]
            for k,(title,subtitle) in enumerate(labels):
                x=k*600;d.text((x+22,120),title,font=font(31,True),fill='#152a3e')
                d.text((x+22,160),subtitle,font=font(24),fill='#36536c')
                path=(BASE/f'source_frames/{frame:04d}.png' if k==0 else
                      (BASE if k==1 else CAND)/f'render-{view}/{frame:04d}.png')
                im=Image.open(path).convert('RGBA')
                if overlay and k==2:
                    dr=ImageDraw.Draw(im);lookup={b['name']:b for b in bones[view][str(frame)]}
                    for b in lookup.values():
                        if b['parent']:
                            p0=lookup[b['parent']]['endpoints'][0];p1=b['endpoints'][0]
                            dr.line((*p0,*p1),fill='#112b43',width=8)
                            dr.line((*p0,*p1),fill='#4cf0eb',width=4)
                        x0,y0=b['endpoints'][0];dr.ellipse((x0-4,y0-4,x0+4,y0+4),fill='#ffe26a')
                im.thumbnail((590,460),Image.Resampling.LANCZOS)
                canvas.paste(im,(x+(600-im.width)//2,202+(460-im.height)//2),im)
            d.text((24,665),f'Source frame {frame} | 3x slow inspection | repeating excerpt, not a qualified loop'+
                   (' | actual rig X-ray overlay' if overlay else ''),font=font(24),fill='#18354d')
            canvas.save(folder/f'{frame-15:04d}.png')
        for slow in [False,True]:
            suffix='-slow' if slow else ''
            movie=OUT/f'comparison-{tag}{suffix}.mp4'
            # Native output gets an accurate playback caption rather than reuse
            # the slow inspection caption baked above.
            source=folder
            if not slow:
                source=OUT/f'comparison-{tag}-native-frames';source.mkdir(exist_ok=False)
                for f in range(5):
                    im=Image.open(folder/f'{f:04d}.png');dr=ImageDraw.Draw(im)
                    dr.rectangle((0,658,1800,720),fill='#e7edf4')
                    dr.text((24,665),f'Source frame {f+15} | native 6fps sample playback | five poses only'+
                            (' | actual rig X-ray overlay' if overlay else ''),font=font(24),fill='#18354d')
                    im.save(source/f'{f:04d}.png')
            subprocess.run(['ffmpeg','-v','error','-y','-framerate','2' if slow else '6','-i',str(source/'%04d.png'),
                            '-frames:v','5','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(movie)],check=True)
            if slow:
                subprocess.run(['ffmpeg','-v','error','-y','-i',str(movie),'-filter_complex',
                                'scale=1200:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',
                                str(OUT/f'comparison-{tag}-slow.gif')],check=True)
        if not overlay:
            sheet=Image.new('RGB',(1800,1800),'#e7edf4')
            for i in range(5):
                im=Image.open(folder/f'{i:04d}.png');im=im.resize((1800,720),Image.Resampling.LANCZOS)
                im.thumbnail((1800,360),Image.Resampling.LANCZOS)
                sheet.paste(im,((1800-im.width)//2,i*360))
            sheet.save(OUT/f'review-{view}.jpg',quality=95)
print('Packaged native and slow actual-export comparisons.')
