"""Readable static truth/reconstruction comparisons and hash-bound review."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/out/sam_calibration'


def main():
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
    report=json.loads((OUT/'measurements.json').read_text())
    for frame in [0,15]:
        sheet=Image.new('RGB',(1920,972),(245,245,247));draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(report['rows']):
            label=row['pose']
            paths=[OUT/(label+'.png'),OUT/label/f'recovered-source-{frame:02d}.png',OUT/(label+'-orthogonal.png'),OUT/label/f'recovered-orthogonal-{frame:02d}.png']
            for j,(path,title) in enumerate(zip(paths,['Known pose / source view','SAM / source view','Known pose / other view','SAM / other view'])):
                foreground=Image.open(path).convert('RGBA');bg=Image.new('RGBA',foreground.size,(230,230,233,255));bg.alpha_composite(foreground)
                sheet.paste(bg.convert('RGB').resize((480,270)),(j*480,i*324+27))
                draw.text((j*480+8,i*324+3),label+' — '+title,fill='black',font=font)
            torso=row['segment_direction_error_deg']['torso']['median']
            arms=[row['segment_direction_error_deg'][n]['median'] for n in ['left_upperarm','right_upperarm','left_forearm','right_forearm']]
            draw.text((10,i*324+299),f'Median direction error: torso {torso:.1f}° | upper arms {arms[0]:.1f}° / {arms[1]:.1f}° | forearms {arms[2]:.1f}° / {arms[3]:.1f}°',fill='black',font=font)
        sheet.save(OUT/f'comparison-frame-{frame:02d}.jpg',quality=95)


if __name__=='__main__':main()
