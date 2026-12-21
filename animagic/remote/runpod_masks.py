"""Per-frame character masks for a clip (rembg), downscaled, for the silhouette term.  python runpod_masks.py in.mp4 out.npz [width]"""
import os, sys
import cv2, numpy as np
from rembg import new_session, remove
os.environ.setdefault("U2NET_HOME", "/workspace/weights/rembg")
src, dst = sys.argv[1], sys.argv[2]; width = int(sys.argv[3]) if len(sys.argv) > 3 else 320
session = new_session("u2net"); cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
masks = []; size = None
while True:
    ok, bgr = cap.read()
    if not ok: break
    if size is None:
        h, w = bgr.shape[:2]; size = (w, h); scale = width / w; small = (width, int(round(h * scale)))
    rgba = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), session=session)
    alpha = cv2.resize(rgba[..., 3], small, interpolation=cv2.INTER_AREA)
    masks.append((alpha.astype(np.float32) / 255.0))
masks = np.stack(masks)
np.savez_compressed(dst, masks=masks.astype(np.float16), fps=np.float64(fps), source_size=np.array(size), mask_size=np.array(small))
print(f"masks {masks.shape} from {size} -> {small}, mean coverage {masks.mean():.3f}")
