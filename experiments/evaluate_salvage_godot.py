"""Check engine-imported skin motion, declared locomotion and loop playback."""
import argparse
import json
from pathlib import Path
import numpy as np
from animagic import vcache
from animagic.rig import load_rig
from animagic.stages.motion_quality import evaluate_mesh
from experiments.repair_salvage_skin import strain_report


def evaluate(out: Path, binary: Path):
    rig = load_rig(out/'rig_data.npz')
    meta = json.loads(binary.with_suffix('.bin.json').read_text())
    vertices = np.fromfile(binary, dtype='<f4').reshape(meta['frames'], meta['vertices'], 3)
    rest = np.fromfile(str(binary)+'.rest.bin', dtype='<f4').reshape(-1, 3)
    faces = np.asarray(meta['indices']).reshape(-1, 3)
    canonical = lambda f: sorted(map(tuple, np.sort(f, axis=1)))
    if not np.allclose(rest, rig.verts_world, atol=1e-6, rtol=0) or canonical(faces) != canonical(rig.faces):
        raise ValueError('Imported mesh correspondence was not preserved')
    cache = dict(verts=vertices, faces=rig.faces, fps=meta['fps'], up='z')
    vcache.save(binary.with_suffix('.npz'), **cache)
    quality = evaluate_mesh(rig, cache, playback='loop')
    original = load_rig('runs/salvage-pear/rig/rig_data.npz')
    quality['original_region_strain'] = strain_report(original, vertices[:, np.load(out/'source_vertex_mapping.npy')])
    controls = json.loads((out/'conditioning_result.json').read_text())
    # Run clips are actor-relative; world motion follows the declared belt speed.
    # Stance phases are frozen from the earlier reconstruction, not reselected
    # from this candidate to improve its score.
    speed = controls['belt_speed']; duration = meta['duration']; fps = meta['fps']
    phase = np.arange(len(vertices)-1)/fps/duration*28
    v = vertices[:-1].astype(float); floor = rig.verts_world[:, 2].min()
    contact = []
    for j, side in enumerate('LR'):
        ids = np.flatnonzero((rig.weights[:, rig.bone_names.index(side+'_Foot')] > .7) &
                            (rig.verts_world[:, 2] < floor+.006*rig.diag))
        center = v[:, ids].mean(1)
        distance = (phase-controls['stance_centers'][j]+14)%28-14
        support = (abs(distance) <= 3) & (abs(np.roll(distance, -1)) <= 3)
        velocity = (np.roll(center, -1, 0)-center)*fps
        slip = float(np.linalg.norm(velocity[support, :2]-[0, speed], axis=1).max()/rig.diag*100)
        spread = float(np.ptp(v[:, ids, 2], axis=1)[support].max()/rig.diag*100)
        height = float((v[:, ids, 2].min(1)[support]-floor).max()/rig.diag*100)
        contact.append(dict(side=side, support_frames_count=int(support.sum()), slip_pct_diag_s=slip, sole_spread_pct_diag=spread, sole_max_height_pct_diag=height,
                            passed=slip <= 5 and spread <= 1 and height <= .5))
    quality['declared_locomotion'] = dict(actor_velocity_godot=[0, 0, speed], contact=contact,
        assumptions='Frozen inferred stance centers and belt speed, not ground-truth contact labels.')
    quality['engine'] = meta['engine']
    quality['hermite'] = meta['hermite']
    quality['verified_rest_error'] = float(np.abs(rest-rig.verts_world).max())
    binary.with_suffix('.quality.json').write_text(json.dumps(quality, indent=2)+'\n')
    # Separate coordinate frames explicitly: world translation is required for
    # planted contacts, whereas repeating pose is an actor-relative property.
    travelled = np.tile(vertices[:-1], (3, 1, 1)).astype(float)
    travelled[:, :, 1] -= np.arange(len(travelled))[:, None]/fps*speed
    world = evaluate_mesh(rig, dict(cache, verts=travelled), playback=None)
    binary.with_suffix('.world_quality.json').write_text(json.dumps(world, indent=2)+'\n')
    scoped_checks = {name: check for name, check in quality['checks'].items()}
    world_paws = {paw['bone']: paw for paw in world['paws']}
    for paw in quality['paws']:
        for name, check in paw['checks'].items():
            if name in ('contact_slip_pct_diag_per_second', 'sole_spread_pct_diag'):
                check = world_paws[paw['bone']]['checks'][name]
            scoped_checks[paw['bone']+'/'+name] = check
        scoped_checks[paw['bone']+'/contact_coverage'] = {
            'passed': len(world_paws[paw['bone']]['support_frames']) > 0,
            'eroded_automatic_support_frames': len(world_paws[paw['bone']]['support_frames'])}
    for item in contact:
        scoped_checks[item['side']+'/frozen_phase_contact'] = item
        scoped_checks[item['side']+'/frozen_contact_duration'] = {
            'passed': item['support_frames_count']/fps >= .12,
            'seconds': item['support_frames_count']/fps, 'threshold': .12}
    for side in 'LR':
        strain = quality['original_region_strain'][side+'_Thigh']['peak_pct']
        scoped_checks[side+'/original_leg_region_strain'] = {'passed': strain <= 25, 'peak': strain, 'threshold': 25}
    failures = [name for name, check in scoped_checks.items() if not check['passed']]
    qualification = dict(status='needs_review' if failures else 'passed_target_engine_checks',
        failed_checks=failures, checks=scoped_checks, engine=meta['engine'], fps=fps,
        contract='Actor-relative periodic pose with explicit Hermite player; actor travels at declared velocity. Contact evaluated in world space over three cycles.',
        actor_velocity_godot=[0, 0, speed],
        not_checked=quality['not_checked'],
        limitation='Applies to this clip, rig and player. Does not approve plain GLB interpolation or unseen animations.')
    binary.with_suffix('.qualification.json').write_text(json.dumps(qualification, indent=2)+'\n')
    print(json.dumps(dict(failed_checks=quality['failed_checks'],
        acceleration=quality['checks']['abrupt_acceleration_pct_diag_per_second2']['peak'],
        penetration=quality['checks']['ground_penetration']['peak'], contact=contact), indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('binary',type=Path)
    args=p.parse_args();evaluate(args.out,args.binary)
