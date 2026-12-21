"""GPU-side skeleton solve (tracks + prior + silhouette) on the pod.  python runpod_solve.py --bundle b.npz --out r.npz

The bundle is an .npz written by animagic.stages.bundle.write_bundle. Needs the animagic package on PYTHONPATH."""
import argparse, json, time
import numpy as np, torch
from animagic.camera import PinholeCamera
from animagic.rig import RigData
from animagic.stages.fit import lbs
from animagic.stages.ik import hinge_axes_from_motion, solve_ik_views, track_point_weights


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--w-sil", type=float, default=None); ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--sil-sigma", type=float, default=1e-2); ap.add_argument("--sil-mode", default="both"); a = ap.parse_args()
    b = np.load(a.bundle, allow_pickle=False); meta = json.loads(str(b["meta"]))
    rig = RigData(verts_world=b["rig_verts_world"].astype(np.float64), verts_arm=b["rig_verts_arm"].astype(np.float64), faces=b["rig_faces"],
                  weights=b["rig_weights"].astype(np.float64), heads=b["rig_heads"], tails=b["rig_tails"], rest_rot=b["rig_rest_rot"],
                  parents=b["rig_parents"], arm_world=b["rig_arm_world"], bone_names=meta["bone_names"], objects=[])
    cam = PinholeCamera(**{k: (np.array(v) if isinstance(v, list) else v) for k, v in meta["camera"].items()})
    views = []
    for k in range(meta["n_views"]):
        views.append(dict(cams=cam, vert_idx=b[f"v{k}_idx"], tracks=b[f"v{k}_tracks"].astype(np.float64), visibility=b[f"v{k}_vis"],
                          frame_map=b[f"v{k}_fmap"], learn_camera=False))
    T = int(meta["T"]); fps = float(meta["fps"]); st = meta["settings"]
    w_sil = st["w_sil"] if a.w_sil is None else a.w_sil; iters = st["iters"] if a.iters is None else a.iters
    prior = b["prior"].astype(np.float64) if "prior" in b.files else None
    sil = None
    if w_sil > 0 and "masks" in b.files:
        masks = b["masks"].astype(np.float32); h, w = masks.shape[1:]
        s = w / cam.width
        scam = PinholeCamera(R_wc=cam.R_wc, t_wc=cam.t_wc, f_px=cam.f_px * s, cx=cam.cx * s, cy=cam.cy * s, width=w, height=h)
        sil = dict(masks=masks, cam=scam, frame_map=b["mask_fmap"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    common = dict(prior3d=prior, w_prior3d=st["w_prior"] if prior is not None else 0.0, prior3d_depth_only=False,
                  silhouette=sil, w_sil=w_sil, sil_sigma=a.sil_sigma, sil_mode=a.sil_mode, device=dev, dtype=torch.float32,
                  log=lambda m: print(m, flush=True))
    t0 = time.time()
    res = solve_ik_views(rig, views, T, fps, __import__("pathlib").Path("/tmp/solve_pass1.bvh"), iters=iters, **common)
    route_norm = res.reproj_norm
    if st.get("two_pass", True):
        for v in views:
            fm = v["frame_map"]
            vw = np.stack([rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, res.R_world[t], res.t_root[t]))[v["vert_idx"]] for t in fm])
            resid = np.linalg.norm(np.stack([cam.project(vw[k]) for k in range(len(fm))]) - v["tracks"], axis=2)
            v["point_weights"] = track_point_weights(resid, v["visibility"], res.char_height_px)
        axes = hinge_axes_from_motion(res.R_world, rig.parents)
        res = solve_ik_views(rig, views, T, fps, __import__("pathlib").Path("/tmp/solve_pass2.bvh"), iters=iters,
                             hinge_axes=axes, w_hinge=st.get("w_hinge", 2.0), **common)
    np.savez_compressed(a.out, R_world=res.R_world.astype(np.float32), t_all=res.t_root.astype(np.float32),
                        reproj_px_median=res.reproj_px_median, char_height_px=res.char_height_px, route_norm=route_norm,
                        seconds=time.time() - t0, w_sil=w_sil)
    print(f"done in {time.time() - t0:.0f}s: reproj {res.reproj_px_median:.2f}px (device {dev}, w_sil {w_sil})", flush=True)


if __name__ == "__main__":
    main()
