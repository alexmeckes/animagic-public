"""Show supplied geometry and its encode/decode result; no animation claim."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

P = Path(__file__).resolve().parent/'out/dog_turn_hop_pose_anchor'


def font(n, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf', n)


def place(image, path, box):
    p = Image.open(path).convert('RGBA')
    p.thumbnail(box[2:], Image.Resampling.LANCZOS)
    image.paste(p, (box[0]+(box[2]-p.width)//2, box[1]+(box[3]-p.height)//2), p)


for view in ['x', 'minus_x', 'quarter']:
    folder = P/f'render-preflight-{view}'
    complete = (folder/'roundtrip.png').exists()
    paths = [P/'input/0017.png', folder/'aligned.png', folder/('roundtrip.png' if complete else 'direct.png')]
    labels = [('AI VIDEO', 'Frame 17 / 2.83 seconds'), ('CLEAN JUMP CONSTRAINT', 'After recorded scale/rotation fit'),
              ('ENCODED THEN DECODED' if complete else 'BEFORE ALIGNMENT', 'No smoothing or mesh repair')]
    image = Image.new('RGB', (1500, 740), '#e7edf4')
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 1500, 95), fill='#14283b')
    d.text((24, 16), 'Does the clean pose survive conversion?', font=font(34, True), fill='white')
    d.text((24, 61), 'Preflight before using the jump as an extra motion-generation constraint', font=font(23), fill='#c0d3e6')
    for k, (path, (title, subtitle)) in enumerate(zip(paths, labels)):
        x = 10+k*500
        d.rounded_rectangle((x, 110, x+480, 622), radius=12, fill='#f8fafc')
        d.text((x+12, 128), title, font=font(24, True), fill='#142d46')
        d.text((x+12, 167), subtitle, font=font(21), fill='#476078')
        place(image, path, (x+5, 206, 470, 390))
    d.text((24, 645), 'Static shape diagnostic. These are unrigged meshes, not a finished game animation.', font=font(23, True), fill='#142d46')
    d.text((24, 685), 'Alignment is inferred from the imperfect temporal pose. Hidden anatomy remains uncertain.', font=font(22), fill='#6b4e2d')
    image.save(P/f'preflight-{view}.png')
