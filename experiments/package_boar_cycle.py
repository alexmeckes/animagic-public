"""Package three real Godot repetitions of the derived bone walk."""
from pathlib import Path
import hashlib
import json

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "experiments/out/boar_walk"
OUT = CASE / "cycle"
FRAMES = OUT / "preview-frames"
FRAMES.mkdir(exist_ok=True)


def font(size):
    path = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


for frame in range(121):
    src = OUT / "godot_check/render24-three-laps" / f"{frame:04d}.png"
    image = Image.open(src).convert("RGB").crop((150, 160, 750, 560)).resize((960, 640), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (960, 768), "#1b2532")
    panel.paste(image, (0, 72))
    draw = ImageDraw.Draw(panel)
    draw.text((24, 13), "GODOT WALK LOOP  •  ACTUAL RIGGED GLB", font=font(31), fill="white")
    draw.text((24, 718), f"Lap {min(frame // 40 + 1, 3)} / 3   |   1.67 s cycle   |   28 animated bones", font=font(21), fill="white")
    draw.text((24, 746), "Gameplay cycle derived from the AI clip; hoof contact still under review", font=font(15), fill="#cad5e2")
    panel.save(FRAMES / f"{frame:04d}.jpg", quality=92, subsampling=0)

record = {
    "frames": 121, "fps": 24, "period_seconds": 10 / 6,
    "source": "Actual Godot 4.7 rendered playback of imported 28-bone GLB, repeated three times",
    "hashes": {name: hashlib.sha256((CASE / name).read_bytes()).hexdigest() for name in ["boar-walk-loop.glb", "cycle/godot_check/parity.json", "cycle/godot_check/loop-three-review.json"]},
    "limits": "Periodicity and engine playback verified; exact planted-hoof contacts and source-true hidden-side motion remain unqualified.",
}
(OUT / "preview-provenance.json").write_text(json.dumps(record, indent=2) + "\n")
print("Packaged", len(list(FRAMES.glob("*.jpg"))), "game loop frames")
