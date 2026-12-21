"""Diagnostic: silhouette of a solved pose vs the video mask. python runpod_sil_diag.py bundle.npz result.npz out_prefix"""
import json, sys, numpy as np, torch
from pytorch3d.renderer import BlendParams, MeshRasterizer, MeshRenderer, PerspectiveCameras, RasterizationSettings, SoftSilhouetteShader
from pytorch3d.structures import Meshes
from animagic.camera import PinholeCamera
from animagic.rig import RigData
from animagic.stages.fit import lbs
b = np.load(sys.argv[1]); r = np.load(sys.argv[2]); prefix = sys.argv[3]; meta = json.loads(str(b["meta"]))
rig = RigData(verts_world=b["rig_verts_world"].astype(np.float64), verts_arm=b["rig_verts_arm"].astype(np.float64), faces=b["rig_faces"],
              weights=b["rig_weights"].astype(np.float64), heads=b["rig_heads"], tails=b["rig_tails"], rest_rot=b["rig_rest_rot"],
              parents=b["rig_parents"], arm_world=b["rig_arm_world"], bone_names=meta["bone_names"], objects=[])
cam = PinholeCamera(**{k: (np.array(v) if isinstance(v, list) else v) for k, v in meta["camera"].items()})
masks = b["masks"].astype(np.float32); T = masks.shape[0]; dev = "cuda"
R, t = r["R_world"].astype(np.float64), r["t_all"].astype(np.float64)
faces = torch.tensor(rig.faces, dtype=torch.long, device=dev)
for (h, w) in ((180, 320), (360, 640)):
    s = w / cam.width; Dg = np.diag([-1.0, 1.0, -1.0])
    p3c = PerspectiveCameras(R=torch.tensor((cam.R_wc.T @ Dg)[None], dtype=torch.float32, device=dev), T=torch.tensor((Dg @ cam.t_wc)[None], dtype=torch.float32, device=dev),
                             focal_length=torch.tensor([[cam.f_px * s, cam.f_px * s]], device=dev), principal_point=torch.tensor([[cam.cx * s, cam.cy * s]], device=dev),
                             in_ndc=False, image_size=torch.tensor([[h, w]], device=dev), device=dev)
    for name, blur in (("hard", 0.0), ("soft", float(np.log(1.0 / 1e-4 - 1.0) * 1e-4))):
        bp = BlendParams(sigma=1e-4, gamma=1e-4)
        rend = MeshRenderer(rasterizer=MeshRasterizer(cameras=p3c, raster_settings=RasterizationSettings(image_size=(h, w), blur_radius=blur, faces_per_pixel=25 if blur else 1)), shader=SoftSilhouetteShader(blend_params=bp))
        ious = []
        import torch.nn.functional as F
        mk = torch.tensor(masks, device=dev)[:, None]                                   # (T,1,h0,w0)
        mk = F.interpolate(mk, size=(h, w), mode="bilinear", align_corners=False)[:, 0] if (h, w) != tuple(masks.shape[1:]) else mk[:, 0]
        for k in range(0, T, 8):
            vw = torch.tensor(rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, R[k], t[k])), dtype=torch.float32, device=dev)
            a = rend(Meshes(verts=vw[None], faces=faces[None]))[0, ..., 3]
            m = mk[k]
            inter = (a * m).sum(); union = (a + m - a * m).sum(); ious.append(float(inter / union))
            if (h, w) == (360, 640) and k in (0, 40, 80):
                import cv2
                ov = np.zeros((h, w, 3), np.uint8); ov[..., 2] = (m.cpu().numpy() * 255).astype(np.uint8); ov[..., 1] = (a.cpu().numpy() * 255).astype(np.uint8)
                cv2.imwrite(f"{prefix}_overlay_{name}_{k:03d}.png", ov)
        print(f"{w}x{h} {name}: IoU mean {np.mean(ious):.3f} min {np.min(ious):.3f} | mask coverage {float(mk.mean()):.3f}", flush=True)
