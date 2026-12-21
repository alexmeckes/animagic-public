"""Local CPU/MPS/CUDA worker in the configured MoCapAnything environment.

No provider calls or downloads. Each invocation writes into a fresh stage attempt.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from animagic.mocap import batch_values, write_json


def device_for(requested):
    import torch
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested CUDA is unavailable')
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('Requested MPS is unavailable')
    return requested


def crop_alpha(rgb, alpha):
    from PIL import Image, ImageOps
    if alpha.shape != rgb.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError('Expected uint8 alpha matching RGB dimensions')
    y, x = np.where(alpha > 0)
    if not len(x):
        raise ValueError('Empty foreground; refusing to invent a crop')
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
    w, h = x1-x0, y1-y0
    a = alpha.astype(np.float32)[..., None]/255
    comp = np.clip(rgb*a+255*(1-a), 0, 255).astype(np.uint8)
    px = int(w*.1) if w > h else int(int(h*.1)+(h-w)/2)
    py = int(int(w*.1)+(w-h)/2) if w > h else int(h*.1)
    image = ImageOps.expand(Image.fromarray(comp[y0:y1, x0:x1]), (px, py, px, py), fill='white')
    return image, [x0, y0, x1, y1, px, py]


def prepare(request, config, out, device):
    import cv2
    import torch
    from PIL import Image
    from torchvision.transforms import functional as TF
    cap = cv2.VideoCapture(request['video'])
    fps = cap.get(cv2.CAP_PROP_FPS)
    images = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(images) < 2 or fps <= 0:
        raise ValueError('Invalid or empty conditioning video')
    duration = len(images)/fps
    T = config['frames']
    # Explicit timestamps, starting at zero; no duplicated first-frame workaround.
    indices = np.minimum((np.arange(T)*len(images)/T).astype(int), len(images)-1)
    effective_fps = T/duration
    mode = config['foreground']
    masks = None
    if mode == 'masks':
        masks = np.load(config['masks'])['alpha']
        if masks.shape != (len(images), *images[0].shape[:2]) or masks.dtype != np.uint8:
            raise ValueError('Masks must match every conditioning-video frame and resolution')
    model = None
    if mode == 'rmbg':
        from preprocess.briarmbg import BriaRMBG
        model = BriaRMBG.from_pretrained(str(Path(config['models'])/'bria'), local_files_only=True).float().to(device).eval()
    for name in ('frames', 'masks', 'crops'):
        (out/name).mkdir()
    boxes, edge_frames = [], []
    for i, index in enumerate(indices):
        rgb = images[index]
        if mode == 'masks':
            alpha = masks[index]
        elif mode == 'black-matted':
            # Explicit compatibility mode for the saved, premultiplied experiment.
            alpha = (rgb.max(-1)>24).astype(np.uint8)*255
            contours, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            alpha[:] = 0
            cv2.drawContours(alpha, [c for c in contours if cv2.contourArea(c)>200], -1, 255, -1)
        else:
            pixels = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().to(device)/255
            with torch.inference_mode():
                prediction = model((TF.resize(pixels, [1024, 1024], antialias=True)-.5)[None])[0][0]
                prediction = TF.resize(prediction, list(rgb.shape[:2]), antialias=True)[0, 0]
                span = prediction.max()-prediction.min()
                if float(span) < 1e-8:
                    raise ValueError(f'Constant foreground prediction at frame {i}')
                alpha = ((prediction-prediction.min())/span*255).byte().cpu().numpy()
            _, alpha = cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            count, components, stats, _ = cv2.connectedComponentsWithStats(alpha)
            keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 200)
            keep = keep[keep != 0]
            alpha = np.isin(components, keep).astype(np.uint8)*255
        crop, box = crop_alpha(rgb, alpha)
        boxes.append(box)
        if np.any(alpha[0]) or np.any(alpha[-1]) or np.any(alpha[:, 0]) or np.any(alpha[:, -1]):
            edge_frames.append(i)
        Image.fromarray(rgb).save(out/'frames'/f'{i:04d}.png')
        Image.fromarray(alpha).save(out/'masks'/f'{i:04d}.png')
        crop.save(out/'crops'/f'{i:04d}.png')
    rgba = np.array(Image.open(request['reference']).convert('RGBA'))
    if np.all(rgba[..., 3] == 255):
        raise ValueError('Reference must be an RGBA rest render with background transparency')
    reference, refbox = crop_alpha(rgba[..., :3], rgba[..., 3])
    reference.save(out/'reference_crop.png')
    z = dict(np.load(request['rig_input']))
    z.update(fps=effective_fps, frame_indices=indices, timestamps=np.arange(T)/effective_fps)
    np.savez_compressed(out/'rig_input.npz', **z)
    write_json(out/'conditioning.json', dict(source_frames=len(images), source_fps=fps,
        duration=duration, frames=T, fps=effective_fps, selected_indices=indices.tolist(),
        foreground=mode, boxes=boxes, reference_box=refbox, touches_image_edge=edge_frames,
        limitations=['Foreground and source camera remain assumptions; inspect saved masks/crops.',
                     'black-matted mode infers silhouette from a previously composited image.']))
    return dict(rig_input=str(out/'rig_input.npz'), crops=str(out/'crops'),
                reference=str(out/'reference_crop.png'), frames=T, fps=effective_fps,
                conditioning=str(out/'conditioning.json'))


def features(request, config, out, device):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, Dinov2Model, T5EncoderModel, T5Tokenizer
    from preprocess.build_species_info import auto_clean
    z = np.load(request['rig_input'])
    names = z['names'].tolist()
    cleaned = [auto_clean(n) for n in names]
    model_dir = Path(config['models'])
    tokenizer = T5Tokenizer.from_pretrained(str(model_dir/'t5'), local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(str(model_dir/'t5'), local_files_only=True).float().to(device).eval()
    tokens = tokenizer(cleaned, return_tensors='pt', padding=True).to(device)
    with torch.inference_mode():
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens['attention_mask'][..., None]
        joint = ((hidden*mask).sum(1)/mask.sum(1).clamp(min=1)).float().cpu().numpy()
    np.save(out/'joint_t5.npy', joint)
    write_json(out/'joint_names.json', dict(original=names, cleaned=cleaned,
        collisions=sorted({n for n in cleaned if cleaned.count(n)>1})))
    del encoder, hidden, tokens
    if device == 'mps':
        torch.mps.empty_cache()
    processor = AutoImageProcessor.from_pretrained(str(model_dir/'dino'), local_files_only=True, use_fast=False)
    # Float32 is required by the saved MPS image-encoder parity result.
    encoder = Dinov2Model.from_pretrained(str(model_dir/'dino'), local_files_only=True, torch_dtype=torch.float32).to(device).eval()
    paths = [Path(request['reference'])]+sorted(Path(request['crops']).glob('*.png'))
    data = []
    for i in range(0, len(paths), 4):
        pixels = processor(images=[Image.open(p).convert('RGB') for p in paths[i:i+4]], return_tensors='pt').pixel_values.float().to(device)
        np.save(out/f'encoder_pixels_{i:04d}.npy', pixels.cpu().numpy())
        with torch.inference_mode():
            data.append(encoder(pixels).last_hidden_state.float().cpu().numpy())
        print(f'DINO {min(i+4, len(paths))}/{len(paths)}', flush=True)
    result = np.concatenate(data)
    if not np.isfinite(result).all() or not np.isfinite(joint).all():
        raise ValueError('Nonfinite image or joint features')
    np.savez_compressed(out/'image_features.npz', reference=result[0], video=result[1:])
    return dict(image_features=str(out/'image_features.npz'), joint_features=str(out/'joint_t5.npy'),
                dino_precision='float32', device=device)


def predict(request, config, out, device):
    import torch
    import yaml
    from utils.config_utils import instantiate_from_config
    from preprocess.build_species_info import create_topology_edge_relations
    z = np.load(request['rig_input'])
    features = np.load(request['image_features'])
    edge, hop = create_topology_edge_relations(z['parents'])
    values = batch_values(z, np.load(request['joint_features']), features['video'], features['reference'], edge, hop)
    np.savez_compressed(out/'batch.npz', **values)
    batch = {k: torch.as_tensor(np.array(v)[None], device=device) for k, v in values.items()}
    batch['species'] = ['custom']
    config_path = Path(config['upstream'])/'examples/custom_rig/inference.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    cfg['model']['attention_kwargs']['seq_len'] = len(features['video'])
    model = instantiate_from_config(cfg['model']).float()
    state = torch.load(Path(config['models'])/'weights/video2pos2rot_epoch60.pt', map_location='cpu', weights_only=True)['model']
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    del state
    model = model.to(device).eval()
    started = time.monotonic()
    with torch.inference_mode():
        result = model(batch, attention_kwargs=cfg['model']['attention_kwargs'], pose_source_mode='pred',
                       stage_cb=lambda message: print(message, flush=True))
    J = len(z['parents'])
    pos = result['pred_position'][0, :, :J].float().cpu().numpy()
    r6 = result['pred_rot6d'][0, :, :J].float().cpu().numpy()
    if not np.isfinite(pos).all() or not np.isfinite(r6).all():
        raise ValueError('Nonfinite learned output')
    # Retain raw learned rotations even when geometric is the selected decoder.
    np.savez_compressed(out/'raw_prediction.npz', position=pos, rot6d=r6)
    return dict(raw_prediction=str(out/'raw_prediction.npz'), batch=str(out/'batch.npz'),
                device=device, precision='float32', strict_checkpoint_load=True,
                inference_seconds=time.monotonic()-started, pose_source='pred', memory_entries=1)


def main():
    import torch
    request = json.loads(Path(sys.argv[1]).read_text())
    config, out = request['config'], Path(request['out'])
    sys.path.insert(0, config['upstream'])
    device = device_for(config['device'])
    torch.set_num_threads(6)
    torch.manual_seed(request.get('seed', 42))
    started = time.monotonic()
    methods = {'inputs': prepare, 'features': features, 'predict': predict}
    result = methods[request['stage']](request, config, out, device)
    result.update(worker_seconds=time.monotonic()-started, device=device)
    write_json(out/'result.json', result)


if __name__ == '__main__':
    main()
