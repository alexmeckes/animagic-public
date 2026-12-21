"""Bounded human-reference MoCapAnything test on the frozen SAM-suite walk.

Stages: prepare/features/predict/review. Model stages use the existing isolated
MoCapAnything Python. SAM 3D outputs are loaded ONLY in the review stage.
"""
from pathlib import Path
import argparse, json, sys, time, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
import salvage_mocapanything as shared
from animagic.mocap import batch_values, fk, rotation6d

OUT = ROOT / 'experiments/out/human_mocap_walk'
OLD = ROOT / 'experiments/out/salvage_mocapanything'
SOURCE = ROOT / 'experiments/out/sam_body4d/human-suite-walk'
sha = shared.sha
def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')

def prepare():
    assert not (OUT / 'protocol.json').exists(), 'Preserve the frozen trial.'
    z = np.load(OUT / 'reference-rig.npz')
    heads, parents = z['heads'], z['parents']
    # Soldier faces +Y. Canonical X is anatomical left, Y up, Z forward.
    C = np.array([[-1., 0, 0], [0, 0, 1], [0, 1, 0]])
    u, _, vt = np.linalg.svd(z['camera_world'][:3, :3].T)
    A = u @ vt
    rest = (heads - heads[0]) @ C.T
    scale = max(abs(rest @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T).max() for a in np.arange(12)*np.pi/6)
    rest /= scale
    ref = (heads - heads[0]) @ A.T / scale
    local = np.tile(np.eye(3), (len(heads), 1, 1)); local[0] = A @ C.T
    ref6 = local[:, :2, :].reshape(-1, 6)
    neutral, gr = fk(local[None], rest, parents)
    error = float(abs(neutral[0] - ref).max())
    assert error < 1e-7 and np.allclose(A.T @ gr[0] @ C, np.eye(3), atol=1e-7)
    offsets = rest.copy(); offsets[1:] -= rest[parents[1:]]
    np.savez_compressed(OUT / 'rig_input.npz', heads=heads, parents=parents, names=z['names'], A=A, C=C, scale=scale, rest=rest, ref=ref, ref6=ref6, offsets=offsets)
    images, fps = shared.frames(SOURCE / 'input.mp4')
    meta = json.loads((SOURCE / 'input.json').read_text())
    assert len(images) == meta['frames'] and fps == meta['fps'] and sha(SOURCE / 'input.mp4') == meta['sha256']
    folder = OUT / 'crops'; folder.mkdir(exist_ok=False)
    boxes, masks = [], {}
    for i, rgb in enumerate(images):
        path = SOURCE / 'output/masks' / f'{i:08d}.png'
        # SAM2 PNGs are palette-indexed object IDs, not grayscale opacity.
        labels = np.array(Image.open(path))
        assert labels.ndim == 2 and set(np.unique(labels)).issubset({0, 1})
        alpha = (labels == 1).astype(np.uint8) * 255
        assert alpha.shape == rgb.shape[:2] and alpha.max() > 0
        crop, box = shared.crop_alpha(rgb, alpha)
        crop.save(folder / f'{i:04d}.png'); boxes.append(box); masks[str(i)] = sha(path)
    rgba = np.array(Image.open(OUT / 'reference.png').convert('RGBA'))
    crop, box = shared.crop_alpha(rgba[..., :3], rgba[..., 3]); crop.save(OUT / 'reference_crop.png')
    save('crop-audit.json', dict(source_boxes=boxes, reference_box=box, mask_hashes=masks))
    (OUT / 'models').symlink_to(OLD / 'models', target_is_directory=True)
    inputs = [SOURCE / 'input.mp4', SOURCE / 'source-review.json', OUT / 'reference-rig.npz', OUT / 'reference.png', ROOT / 'experiments/out/salvage_run_control/reference/Soldier.glb', OLD / 'models/weights/video2pos2rot_epoch60.pt', Path(__file__), ROOT / 'experiments/render_human_mocap_reference.py', ROOT / 'animagic/mocap.py', Path(shared.__file__)]
    save('protocol.json', dict(date='2026-09-15', workflow='Novel-motion video reconstruction on independent normal human anatomy, then gated Salvage transfer',
        hypothesis='Normal human video/reference anatomy makes MoCapAnything usable before target-proportion adaptation.',
        budget='One full 145-frame walk prediction plus one 16-frame known-neutral control; no pose tuning, memory sweep, smoothing or second video.',
        services='Local MPS float32 DINO/T5/MoCapAnything; Blender reference only; existing SAM2 foreground masks reused. No new paid GPU, video generation or SkinTokens.',
        independence='No SAM 3D pose, learned rotation, authored animation or target rig supplied to inference. Shared masks are 2D segmentation observations. Soldier asset contributes only rest anatomy and appearance.',
        reference='49-joint original Soldier/Mixamo hierarchy including fingers; three-quarter rest render; one exact rest pose/rotation memory entry.',
        input_changes_vs_old='Human source/action, human skeleton/proportions/names and rest appearance, masks and native timing change together. This is a practical workflow test, not a proportions-only ablation.',
        inference_contract='Reuse corrected parent-local-offset batch adapter and float32 encoders. Full native timing; no target fitting. Only root position marked static.',
        review_contract='Review root-relative joints and learned-rotation FK separately, in source camera axes and orthogonal view. SAM is a fallible comparator, not ground truth. No per-frame or Procrustes alignment.',
        gate='Transfer only if both legs alternate, torso remains plausibly upright, arms hang/swing and learned rotations retain the action. Reject obvious collapse, tangled limbs, large orientation errors or persistent static arms. Numeric metrics alone cannot accept.',
        numeric_diagnostics='Bone length ratios, root-relative frame steps, pose/FK disagreement and same-anatomy neutral error. Body segment direction disagreement with SAM is comparison only.',
        fps=fps, frames=len(images), scale=float(scale), neutral_fk_max_error=error,
        unknowns=['Monocular hidden depth/limb identity', 'World travel/gravity/contact', 'Unobserved leaf rotations', 'Cross-anatomy generalization'],
        source_review=json.loads((SOURCE / 'source-review.json').read_text()),
        upstream_commit='c99fb22c2f6001958c73c197065322b98ca0b93b', model_revision='4b8c28e69aea9e39610264818d83153d59219bd6',
        hashes={str(p.relative_to(ROOT)): sha(p) for p in inputs}))
    sheet = Image.new('RGB', (1280, 512), 'white')
    for k, i in enumerate(np.linspace(0, len(images)-1, 10).round().astype(int)):
        sheet.paste(Image.open(folder / f'{i:04d}.png').resize((256, 256)), ((k % 5)*256, (k // 5)*256))
    sheet.save(OUT / 'input-sheet.jpg')
    print('Prepared', len(images), 'frames and', len(heads), 'human joints', flush=True)

def features():
    assert not (OUT / 'image_features.npz').exists()
    shared.OUT = OUT
    shared.features()

def predict():
    import torch, yaml
    from utils.config_utils import instantiate_from_config
    from preprocess.build_species_info import create_topology_edge_relations
    assert not (OUT / 'raw_prediction.npz').exists()
    torch.set_num_threads(6); torch.manual_seed(42)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    z = np.load(OUT / 'rig_input.npz'); f = np.load(OUT / 'image_features.npz')
    edge, hop = create_topology_edge_relations(z['parents'])
    joint_features = np.load(OUT / 'joint_t5.npy')
    cfg = yaml.safe_load((OLD / 'upstream/examples/custom_rig/inference.yaml').read_text())
    model = instantiate_from_config(cfg['model']).float()
    cp = torch.load(OLD / 'models/weights/video2pos2rot_epoch60.pt', map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in cp['model'].items()}, strict=True)
    del cp
    model = model.to(device).eval()
    reports = {}
    for mode, images in [('walk', f['video']), ('neutral', np.repeat(f['reference'][None], 16, 0))]:
        values = batch_values(z, joint_features, images, f['reference'], edge, hop)
        np.savez_compressed(OUT / f'{mode}-batch.npz', **values)
        batch = {k: torch.as_tensor(np.array(v)[None], device=device) for k, v in values.items()}
        batch['species'] = ['HumanSoldier']
        attention = dict(cfg['model']['attention_kwargs'], seq_len=len(images))
        start = time.monotonic()
        with torch.inference_mode():
            result = model(batch, attention_kwargs=attention, pose_source_mode='pred', stage_cb=lambda s: print(mode, s, flush=True))
        J = len(z['parents'])
        pos = result['pred_position'][0, :, :J].cpu().numpy()
        r6 = result['pred_rot6d'][0, :, :J].cpu().numpy()
        local = rotation6d(r6); positions, rotations = fk(local, z['rest'], z['parents'])
        assert np.isfinite(pos).all() and np.isfinite(r6).all()
        filename = 'raw_prediction.npz' if mode == 'walk' else 'neutral_control.npz'
        np.savez_compressed(OUT / filename, position=pos, rot6d=r6, local_rot=local, fk=positions, global_rot=rotations)
        reports[mode] = dict(seconds=time.monotonic()-start, frames=len(images), finite=True, strict_checkpoint=True, device=device, pose_source=str(result['pose_source_info']))
        print(mode, reports[mode], flush=True)
    save('execution.json', reports)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'features', 'predict'])
    globals()[parser.parse_args().stage]()
