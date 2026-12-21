"""Show AI source, real Godot import, and the exported GLB's driving bones."""
from pathlib import Path
import hashlib
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "delivery"
FRAMES = OUT / "comparison-frames"
FRAMES.mkdir(exist_ok=True)
projections = json.loads((OUT / "skeleton-projections24.json").read_text())["source"]
assert len(projections) == 121


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


for frame in range(121):
    sources = [
        OUT / "ai24" / f"{frame:04d}.png",
        CASE / "godot_check/render24" / f"{frame:04d}.png",
        OUT / "render24-source" / f"{frame:04d}.png",
    ]
    assert all(path.exists() for path in sources), frame
    images = [ImageOps.contain(Image.open(path).convert("RGB"), (480, 384), Image.Resampling.LANCZOS) for path in sources]
    xray = Image.blend(images[2], Image.new("RGB", (480, 384), "#132638"), .48)
    skeleton = ImageDraw.Draw(xray)
    for start, end in projections[frame]:
        a = (start[0] * 480 / 900, start[1] * 384 / 720)
        b = (end[0] * 480 / 900, end[1] * 384 / 720)
        skeleton.line([a, b], fill="#081721", width=7)
        skeleton.line([a, b], fill="#73e9ff", width=4)
        skeleton.ellipse((b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4), fill="#ffca6b", outline="#18202a", width=1)
    images[2] = xray
    canvas = Image.new("RGB", (1440, 532), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    columns = [
        ("AI VIDEO", "Generated source footage", "#432c61"),
        ("GODOT PLAYBACK", "Imported textured GLB", "#174b67"),
        ("DRIVING SKELETON", "Same GLB · 28 bones · x-ray", "#173c4e"),
    ]
    for col, (title, subtitle, color) in enumerate(columns):
        left = col * 480
        draw.rectangle((left, 0, left + 480, 86), fill=color)
        draw.text((left + 20, 12), title, font=font(28), fill="white")
        draw.text((left + 20, 52), subtitle, font=font(18), fill="#e6edf5")
        canvas.paste(images[col], (left + (480 - images[col].width) // 2, 86 + (384 - images[col].height) // 2))
    draw.rectangle((0, 470, 1440, 532), fill="#1b2532")
    draw.text((20, 483), f"{frame / 24:.2f} s  |  Original boar mesh and texture  |  Actual animated skin in Godot", font=font(20), fill="white")
    draw.text((20, 509), "Recovered one-shot walk · ground contact and seamless looping still need qualification", font=font(15), fill="#c9d6e4")
    canvas.save(FRAMES / f"{frame:04d}.jpg", quality=91, subsampling=0)

record = {
    "frames": 121, "fps": 24,
    "columns": ["original AI source video", "actual Godot-rendered imported skeletal GLB", "same exported GLB reimported in Blender with its actual projected 28-bone hierarchy"],
    "sync": "Video native frame i; Blender/Godot exported animation at i/24 seconds",
    "limits": "X-ray lines are projected from the exported hierarchy; one-shot clip is not a qualified loop or contact solve.",
    "hashes": {str(path.relative_to(ROOT)): sha(path) for path in [CASE / "source.mp4", CASE / "boar-walk-rigged.glb", OUT / "skeleton-projections24.json", CASE / "godot_check/parity.json"]},
}
(OUT / "comparison-provenance.json").write_text(json.dumps(record, indent=2) + "\n")
print("Packaged", len(list(FRAMES.glob("*.jpg"))), "frames")
