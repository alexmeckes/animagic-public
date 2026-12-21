"""Find the pytorch3d camera construction that reproduces our pinhole projection (screen pixels, y down)."""
import json, sys, numpy as np, torch
from pytorch3d.renderer import PerspectiveCameras
b = np.load(sys.argv[1]); V = torch.tensor(b["verts"], dtype=torch.float32)[None]; px_ref = b["pixels"]
R_wc, t_wc, f, cx, cy, W, H = b["R_wc"], b["t_wc"], float(b["f_px"]), float(b["cx"]), float(b["cy"]), int(b["W"]), int(b["H"])
best = None
for name, Rf, tf in [("A: R=R_wc^T, T=t_wc, flip xy", R_wc.T, t_wc), ("B: R=R_wc^T, T=t_wc, flip x only", R_wc.T, t_wc),
                     ("C: R=R_wc, T=t_wc", R_wc, t_wc)]:
    for flipz in (False, True):
        Rm = np.array(Rf, dtype=np.float32).copy(); tm = np.array(tf, dtype=np.float32).copy()
        if flipz:  # our camera looks down -Z, pytorch3d's looks down +Z: flip x and z of camera space
            Dg = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
            if name.startswith("C"): Rm = Dg @ Rm; tm = Dg @ tm
            else: Rm = Rm @ Dg; tm = Dg @ tm
        cam = PerspectiveCameras(R=torch.tensor(Rm)[None], T=torch.tensor(tm)[None], focal_length=torch.tensor([[f, f]]),
                                 principal_point=torch.tensor([[cx, cy]]), in_ndc=False, image_size=torch.tensor([[H, W]]))
        px = cam.transform_points_screen(V)[0, :, :2].numpy()
        dev = np.abs(px - px_ref).max(); best = min(best, (dev, name, flipz), key=lambda x: x[0]) if best else (dev, name, flipz)
        print(f"{name:36s} flipz={flipz}: max dev {dev:9.2f}px")
print("BEST", best)
