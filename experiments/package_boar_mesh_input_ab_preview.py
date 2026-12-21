"""Package synchronized AI-source / two imported-GLB Godot playback columns.

Only the two engine columns share a crop and camera. The AI source is separately
framed to make its subject legible; it is not a calibrated 3D comparison.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BOAR = ROOT / "experiments/out/boar_walk"
OUT = BOAR / "actionmesh_mesh_input_ab"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
PANEL_W, PANEL_H = 720, 576
HEADER, FOOTER = 66, 42
SOURCE_CROP = (100, 80, 800, 640)    # on 900x720 video resize
ENGINE_CROP = (175, 140, 725, 580)   # identical for both actual GLB imports


def panel(image: Image.Image, crop: tuple[int, int, int, int]) -> Image.Image:
    return image.crop(crop).resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)


def main() -> None:
    out_frames = OUT / "preview-triptych-frames"
    out_frames.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(BOAR / "source.mp4"))
    font = ImageFont.truetype(FONT, 25)
    small = ImageFont.truetype(FONT, 17)
    headings = (
        ("AI SOURCE VIDEO", "generated pixels · 24 fps"),
        ("VIDEO-ONLY BASELINE", "original mesh + 28-bone rig · Godot"),
        ("VIDEO + MESH INPUT", "original mesh + 28-bone rig · Godot"),
    )
    chosen = {}
    for i in range(121):
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Source video ended before frame {i}")
        source = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (900, 720)), cv2.COLOR_BGR2RGB))
        baseline = Image.open(OUT / "godot-baseline-actual" / f"{i:04d}.png").convert("RGB")
        native = Image.open(OUT / "godot-native-actual" / f"{i:04d}.png").convert("RGB")
        assert baseline.size == native.size == (900, 720)
        images = (panel(source, SOURCE_CROP), panel(baseline, ENGINE_CROP), panel(native, ENGINE_CROP))
        result = Image.new("RGB", (3*PANEL_W, HEADER+PANEL_H+FOOTER), "#161b22")
        draw = ImageDraw.Draw(result)
        for col, (image, (title, description)) in enumerate(zip(images, headings)):
            x = col*PANEL_W
            result.paste(image, (x, HEADER))
            draw.text((x+20, 10), title, font=font, fill="#f5f7fa")
            draw.text((x+20, 40), description, font=small, fill="#c9d1d9")
            if col:
                draw.line((x, 0, x, HEADER+PANEL_H), fill="#58606c", width=3)
        draw.text((20, HEADER+PANEL_H+8), f"{i/24:04.2f} s  ·  AI source is separately framed; engine columns use the same camera/crop. Ground and contact are unverified.",
                  font=small, fill="#c9d1d9")
        result.save(out_frames / f"{i:04d}.jpg", quality=93, subsampling=0)
        if i in (0, 30, 60, 90, 120):
            chosen[i] = result.copy()
    cap.release()
    if len(chosen) != 5:
        raise RuntimeError("Missing review frames")
    sheet = Image.new("RGB", (3*PANEL_W, len(chosen)*(HEADER+PANEL_H+FOOTER)), "#161b22")
    for row, image in enumerate(chosen.values()):
        sheet.paste(image, (0, row*image.height))
    sheet.save(OUT / "preview-triptych-contact-sheet.jpg", quality=90)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-framerate", "24",
        "-i", str(out_frames / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "19", str(OUT / "preview-triptych.mp4"),
    ], check=True)
    print(OUT / "preview-triptych.mp4")


if __name__ == "__main__":
    main()
