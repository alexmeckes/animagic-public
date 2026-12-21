"""One skeleton-conditioned prediction with evidence at the actual model boundary."""
import copy, hashlib, json, os, random, subprocess, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '/workspace/SkinTokens')
import demo

OUT = Path(os.environ['ANIMAGIC_CONDITIONED_OUT'])
SOURCE = OUT/'input.glb'
SEED = int(os.environ['ANIMAGIC_CONDITIONED_SEED'])


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def dump(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, default=str)+'\n')


def snapshot(asset, name):
    d = {k: np.asarray(getattr(asset, k)) for k in ['vertices', 'faces', 'joints', 'parents', 'skin'] if getattr(asset, k, None) is not None}
    if asset.joint_names is not None: d['joint_names'] = np.array(asset.joint_names)
    np.savez_compressed(OUT/name, **d)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED); random.seed(SEED)
    generation = dict(top_k=5, top_p=.95, temperature=1., repetition_penalty=2., num_beams=10)
    checkpoint = Path(demo.MODEL_CKPTS[0])
    dump('environment.json', {'seed': SEED, 'input_sha256': sha(SOURCE), 'use_skeleton': True,
        'generation': generation, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
        'upstream_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'upstream_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip(),
        'source_hashes': {p: sha(p) for p in ['demo.py', 'src/model/tokenrig.py', 'src/data/transform.py', 'src/rig_package/parser/bpy.py']},
        'script_sha256': sha(__file__)})
    original_post = demo.post_bpy_payload

    def export(asset):
        snapshot(asset, 'prediction_raw.npz')
        variants = {}
        for endpoint, name in [('export', 'raw_native'), ('transfer', 'raw_transfer')]:
            path = OUT/(name+'.glb')
            payload = (dict(asset=copy.deepcopy(asset), filepath=str(path), group_per_vertex=4) if endpoint == 'export'
                       else dict(source_asset=copy.deepcopy(asset), target_path=str(SOURCE), export_path=str(path), group_per_vertex=4))
            if original_post(endpoint, payload) != 'ok': raise RuntimeError('Export failed: '+name)
            variants[name] = {'sha256': sha(path)}
        dump('result.json', {'complete': True, 'predictions': 1, 'use_skeleton': True, 'postprocess': False, 'variants': variants})

    raw = OUT/'raw_prediction.pt'
    if raw.exists():
        if not (OUT/'conditioning.json').exists(): raise RuntimeError('Saved prediction lacks conditioning evidence')
        if not json.loads((OUT/'conditioning.json').read_text()).get('output_preserves_conditioning'): raise RuntimeError('Saved prediction failed conditioning verification')
        export(torch.load(raw, map_location='cpu', weights_only=False)); return
    marker = OUT/'prediction_started.json'
    if marker.exists(): raise RuntimeError('Prior prediction started; never silently resample')
    # Load before creating the prediction marker, so model-startup failures remain distinguishable.
    demo.load_model(str(checkpoint), None)
    dump('transform_config.json', demo.model.transform_config)
    predict = demo.model.predict_step
    generate = demo.model.generate
    calls = {'predict': 0, 'generate': 0}
    evidence = {}

    def checked_predict(batch, *args, **kwargs):
        calls['predict'] += 1
        if calls['predict'] != 1: raise RuntimeError('Prediction budget exceeded')
        tokens = kwargs.get('skeleton_tokens')
        if tokens is None or len(tokens) != 1 or tokens[0] is None: raise RuntimeError('Missing skeleton conditioning')
        tokens = np.asarray(tokens[0])
        batch_tokens = batch['skeleton_tokens'][0][batch['skeleton_mask'][0] == 1].detach().cpu().numpy()
        if not np.array_equal(tokens, batch_tokens): raise RuntimeError('Conditioning tokens differ from loaded skeleton')
        asset = batch['model_input'][0].asset
        snapshot(asset, 'conditioned_input.npz')
        decoded = demo.tokenizer.detokenize(ids=tokens)
        np.savez_compressed(OUT/'conditioning_tokens.npz', tokens=tokens, joints=decoded.joints, parents=np.array(decoded.parents))
        if decoded.joints.shape != asset.joints.shape: raise RuntimeError('Tokenization changed joint count')
        if not np.array_equal(decoded.parents, asset.parents): raise RuntimeError('Tokenization changed hierarchy')
        evidence.update(input_joint_names=asset.joint_names, input_joints=len(asset.joints),
            token_count=len(tokens), token_quantization_max_distance=float(np.linalg.norm(decoded.joints-asset.joints, axis=1).max()),
            prediction_receives_loaded_skeleton=True)
        dump('prediction_started.json', {'seed': SEED, 'source_sha256': sha(SOURCE), 'token_count': len(tokens)})
        result = predict(batch, *args, **kwargs)
        pred = result['results'][0].asset
        error = float(np.max(abs(pred.joints-decoded.joints))) if pred.joints.shape == decoded.joints.shape else None
        preserved = error is not None and error < 1e-7 and np.array_equal(pred.parents, decoded.parents)
        evidence.update(output_preserves_conditioning=preserved, output_vs_decoded_max_coordinate_error=error, calls=calls)
        dump('conditioning.json', evidence)
        # Save even a failed conditional result for diagnosis; never resample it.
        torch.save(pred, raw); snapshot(pred, 'prediction_raw.npz')
        if not preserved: raise RuntimeError('Output changed conditioned skeleton')
        return result

    def checked_generate(*args, **kwargs):
        calls['generate'] += 1
        if calls['generate'] != 1: raise RuntimeError('Generation budget exceeded')
        tokens = kwargs.get('skeleton_tokens')
        if tokens is None: raise RuntimeError('Actual generation received no skeleton')
        actual = tokens.detach().cpu().numpy() if torch.is_tensor(tokens) else np.asarray(tokens)
        expected = np.load(OUT/'conditioning_tokens.npz')['tokens']
        if not np.array_equal(actual, expected): raise RuntimeError('Actual generation skeleton mismatch')
        # The pinned generate API receives shape/normals + skeleton; no original skin weights.
        evidence['generate_argument_names'] = sorted(kwargs)
        evidence['actual_generation_receives_loaded_skeleton'] = True
        return generate(*args, **kwargs)

    demo.model.predict_step = checked_predict
    demo.model.generate = checked_generate
    def capture(endpoint, payload):
        if endpoint != 'export' or 'asset' not in payload: raise RuntimeError('Unexpected export contract')
        export(payload['asset']); return 'ok'
    demo.post_bpy_payload = capture
    demo.run_rig([SOURCE], use_skeleton=True, use_transfer=False, use_postprocess=False,
                 output_paths=[OUT/'unused.glb'], model_ckpt=str(checkpoint), hf_path=None, **generation)


if __name__ == '__main__': main()
