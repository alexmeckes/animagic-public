"""Track query points through a video with CoTracker3 (offline). Runs in the R-DMesh venv on the pod.

  python runpod_track.py --video clip.mp4 --queries q.npy --out tracks.npz [--max-width 768]

queries.npy: (N, 2) float pixel coordinates (x, y) at frame 0, in the video's native resolution.
tracks.npz:  tracks (T, N, 2) native-resolution pixels, visibility (T, N) float in [0,1], fps, size.
"""
import argparse
import os

import cv2
import numpy as np
import torch

CKPT = os.environ.get("COTRACKER_CKPT", "/workspace/weights/cotracker/scaled_offline.pth")


def read_video(path: str, max_width: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = []
    scale = 1.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if not frames:
            h, w = bgr.shape[:2]
            scale = min(1.0, max_width / w)
        if scale < 1.0:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames), fps, scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-width", type=int, default=768)
    ap.add_argument("--chunk", type=int, default=2048, help="queries per forward pass")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    ap.add_argument("--backward", action="store_true", help="also track backward in time from each query frame")
    ap.add_argument("--crop", default=None, help="npz with per-frame window origins (T,2) and size (w,h) in native pixels: "
                                                 "track inside this stabilized crop (CoTracker works at 512x384 internally)")
    a = ap.parse_args()

    from cotracker.predictor import CoTrackerPredictor

    frames, fps, scale = read_video(a.video, a.max_width)
    T, H, W, _ = frames.shape
    qf = np.load(a.queries)
    q = (qf["pixels"] if hasattr(qf, "files") else qf).astype(np.float32) * scale
    qt = qf["t"].astype(np.float32) if (hasattr(qf, "files") and "t" in qf.files) else np.zeros(len(q), np.float32)
    print(f"video {T} frames {W}x{H} (scale {scale:.3f}), {len(q)} queries", flush=True)
    origins = None
    if a.crop:
        cz = np.load(a.crop)
        cw, ch = [int(round(float(v) * scale)) for v in cz["size"]]
        cw, ch = min(cw, W), min(ch, H)
        origins = np.rint(cz["origins"].astype(np.float64) * scale).astype(int)
        origins[:, 0] = np.clip(origins[:, 0], 0, W - cw)
        origins[:, 1] = np.clip(origins[:, 1], 0, H - ch)
        if len(origins) < T:
            origins = np.concatenate([origins, np.repeat(origins[-1:], T - len(origins), axis=0)])
        crop = np.zeros((T, ch, cw, 3), frames.dtype)
        for t in range(T):
            ox, oy = origins[t]
            crop[t] = frames[t, oy:oy + ch, ox:ox + cw]
        frames = crop
        q = (q - origins[np.clip(qt.astype(int), 0, T - 1)]).astype(np.float32)
        print(f"stabilized crop {cw}x{ch} (character magnified {min(W / cw, H / ch):.2f}x for the tracker)", flush=True)
    device = a.device
    model = CoTrackerPredictor(checkpoint=CKPT).to(device)
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(device)  # B T C H W, 0..255
    tracks_all, vis_all = [], []
    with torch.no_grad():
        for i in range(0, len(q), a.chunk):
            qi, ti = q[i:i + a.chunk], qt[i:i + a.chunk]
            queries = torch.from_numpy(np.concatenate([ti[:, None], qi], axis=1))[None].to(device)
            tr, vis = model(video, queries=queries, backward_tracking=a.backward or bool((ti > 0).any()))
            tracks_all.append(tr[0].cpu().numpy())
            vis_all.append(vis[0].cpu().numpy().reshape(T, -1))
            print(f"  tracked {min(i + a.chunk, len(q))}/{len(q)}", flush=True)
    tracks = np.concatenate(tracks_all, axis=1)
    if origins is not None:
        tracks = tracks + origins[:, None, :].astype(tracks.dtype)
    tracks = tracks / scale
    visibility = np.concatenate(vis_all, axis=1).astype(np.float32)
    np.savez_compressed(a.out, tracks=tracks.astype(np.float32), visibility=visibility, fps=np.float64(fps),
                        size=np.array([W / scale, H / scale]))
    print(f"saved {a.out}: tracks {tracks.shape}, mean visibility {visibility.mean():.3f}")


if __name__ == "__main__":
    main()
