"""One fresh natural-fall inference through shared measurement and rejection gates."""
from pathlib import Path
import sys
import json
from itertools import combinations
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.config import Settings
from animagic.rig import load_rig
from animagic.measurements import digest
from animagic.mocap_pipeline import run_mocap_concept
OUT = ROOT/'experiments/out/pipeline_measurement_gates/fall'
CHAR = ROOT/'runs/salvage-conditioned-tumble'


def pin(p):
    return dict(path=str(Path(p).resolve()), sha256=digest(p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'protocol.json').exists(), 'One bounded run; retain existing attempt'
    old = CHAR/'concepts/natural-fall-pipeline-integration--side--mocapanything--one-shot/manifest.json'
    meta = json.loads(old.read_text())['meta']
    runtime = OUT/'mocap.json'; runtime.write_text(json.dumps(meta['settings']['mocap'], indent=2))
    rigpath = CHAR/'rig/rig_data.npz'
    rig = load_rig(rigpath); dom = rig.weights.argmax(1)
    regions = {}
    # Whole triangles partition all faces into limbs and remaining body. No
    # low torso crop: clothing/thigh-weighted surfaces remain part of the check.
    for name, bones in [('left_arm',[13,14,15]), ('right_arm',[19,20,21]),
                        ('left_leg',[1,2,3,4]), ('right_leg',[5,6,7,8])]:
        regions[name] = np.flatnonzero(np.isin(dom[rig.faces], bones).sum(1) >= 2).tolist()
    covered = set(sum(regions.values(), []))
    regions['body'] = sorted(set(range(len(rig.faces)))-covered)
    pairs = list(combinations(regions, 2))
    for name, bone in [('left_hand',15), ('right_hand',21)]:
        regions[name] = np.flatnonzero((dom[rig.faces] == bone).sum(1) >= 2).tolist()
    source = ROOT/'experiments/out/salvage_goofy_fall/reference.mp4'
    camera = CHAR/'rig/turnaround/cameras.json'
    annotations = ROOT/'experiments/out/salvage_landmark_fall/annotations.json'
    labels = json.loads(annotations.read_text())['labels']
    obs = [dict(seconds=o['seconds'], region={'L_palm':'left_hand','R_palm':'right_hand'}[o['point']],
                uv=o['uv'], split=o['split'], radius_px=o['sigma_px']) for o in labels if o['point'] in ('L_palm','R_palm')]
    profile = dict(version=1, rig_sha256=digest(rigpath), frames=64, fps=12.8, substeps=4,
        regions=regions, collision_pairs=pairs, source=pin(source), camera=pin(camera), camera_view='side_high',
        region_provenance='Complete triangles partitioned by majority original skin-weight limb labels; remaining faces form full body, including clothing. No cropped torso hull.',
        observation_provenance=f'Previously agent-checked visible palm proxies in {pin(annotations)}. Broad 18px radii retained; approximate surface correspondences, not exact hand centroids or joint ground truth.',
        observations=obs, assumptions=[
            'Source contains step, trip, hand catch and prone finish; one-shot. Torso rotation and body/hand support are intentional.',
            'Original source-render camera retained; AI camera persistence and near/far identity are assumptions.',
            'Native source timestamps mapped to nearest actual quarter-key export sample; per-observation timing error reported.',
            'Only observed palms have source-position gates. Far legs, hand twist and head orientation have no independent 3D evidence.',
            'Whole limb/body cross-region triangle pairs; within-region folds, containment, continuous collision and contact forces remain unchecked.',
            'Original prepared SkinTokens rig reused; experimental crotch skin patch and walk arm repair are not promoted.',
            'Existing inferred sole/support checks remain diagnostic for a fall, not certified hand/knee/body support labels.'])
    pp = OUT/'measurements.json'; pp.write_text(json.dumps(profile, indent=2)+'\n')
    protocol = dict(path='novel-motion video reconstruction', hypothesis='Shared rejection gates detect crossings and source coverage/fidelity failures in one full fall route.',
        budget='One fresh local MPS float32 inference; existing AI video and prepared SkinTokens rig. No remote GPU, new rigging, solver sweep or repair.',
        expected_finish='Natural trip, hand catch, prone settled ending; torso rotation is allowed.',
        thresholds='Zero nonadjacent triangle crossings in declared pairs at253samples. All22observed palm proxies within original18px radii and visible; fit/heldout reported separately.',
        source=pin(source), rig=pin(rigpath), settings=pin(runtime), measurements=pin(pp),
        regression_report=pin(OUT.parent/'regressions.json'), implementation=pin(__file__),
        limitations=profile['assumptions'])
    (OUT/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    settings = Settings(mocap_config=runtime, measurement_profile=pp, allow_unqualified_rig=True, preview=True)
    summary = run_mocap_concept(settings, 'salvage-conditioned-tumble', 'Natural fall shared measurement gates',
                               source_video=source, view='side', playback='one-shot')
    (OUT/'result.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
