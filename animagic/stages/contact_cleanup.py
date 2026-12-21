"""Contact cleanup with leg constraints and limited grounded body-height correction.

All distances use the world-space mesh diagonal. Contact and terminal rest are
inferences, exposed in the report; they are not ground-truth labels. The original
walking cleanup remains available while this policy is evaluated on more rigs.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .. import bvh
from .fit import build_bvh
from .ik import IKModel, foot_groups, params_from_result


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def paw_groups(rig):
    """Merge sole bones on the same limb, including auxiliary twist branches.

    Walk upward from each low bone until a branch serves another distinct sole.
    Near-coincident sole branches (e.g. calf twist / foot) are merged only when
    their common ancestor is below the body's half-height. No bone names, facing
    axis, bilateral symmetry, or hardcoded number of feet are required.
    """
    raw = foot_groups(rig)
    parents = rig.parents
    def ancestors(b):
        out = []
        while b >= 0:
            out.append(int(b)); b = parents[b]
        return out
    paths = [ancestors(g['bone']) for g in raw]
    clusters = [{i} for i in range(len(raw))]
    floor = float(rig.verts_world[:, 2].min())
    height = float(np.ptp(rig.verts_world[:, 2]))
    heads = rig.arm_to_world(rig.heads)
    for i in range(len(raw)):
        for j in range(i):
            common = next((b for b in paths[i] if b in paths[j]), None)
            same = raw[i]['bone'] in paths[j] or raw[j]['bone'] in paths[i]
            near = np.linalg.norm(rig.verts_world[raw[i]['vert_idx']].mean(0) -
                                  rig.verts_world[raw[j]['vert_idx']].mean(0)) < .15 * height
            if same or (near and common is not None and heads[common, 2] < floor + .5 * height):
                a = next(c for c in clusters if i in c)
                b = next(c for c in clusters if j in c)
                if a is not b:
                    a.update(b); clusters.remove(b)
    groups = []
    for cluster in clusters:
        own = set(b for i in cluster for b in paths[i])
        other = set(b for i in range(len(raw)) if i not in cluster for b in paths[i])
        chain = sorted(own - other)
        # With a single ambiguous contact region, do not rotate the whole rig.
        if not chain or not other:
            continue
        ids = np.unique(np.concatenate([raw[i]['vert_idx'] for i in sorted(cluster)]))
        groups.append({'bone': raw[min(cluster)]['bone'], 'bones': chain, 'vert_idx': ids, 'floor_z': floor,
                       'sole_bones': [raw[i]['bone'] for i in sorted(cluster)]})
        groups[-1]['collision_idx'] = np.flatnonzero(np.isin(rig.weights.argmax(1), chain))
    return groups


def fk(rig, local, root):
    L = Rotation.from_rotvec(local.reshape(-1, 3)).as_matrix().reshape(*local.shape[:2], 3, 3)
    D, P = np.empty_like(L), np.empty_like(local)
    for b, p in enumerate(rig.parents):
        if p < 0:
            D[:, b], P[:, b] = L[:, b], rig.heads[b] + root
        else:
            D[:, b] = D[:, p] @ L[:, b]
            P[:, b] = P[:, p] + np.einsum('tij,j->ti', D[:, p], rig.heads[b] - rig.heads[p])
    return D, P - rig.heads


def leg_correction_axes(rig, groups, leg_ids, front):
    """Rest-chain bend planes, with a facing-based fallback for straight legs.

    Cleanup may bend a limb to reach the floor, but should not solve contact by
    twisting an ankle or curling a toe through the skinned paw.
    """
    fallback = np.linalg.solve(rig.arm_world[:3, :3], np.cross(front, [0, 0, 1.]))
    fallback /= np.linalg.norm(fallback)
    axes = np.zeros((len(leg_ids), 3)); limits = np.zeros(len(leg_ids))
    for group in groups:
        chain = group['bones']
        directions = rig.tails[chain] - rig.heads[chain]
        _, singular, vt = np.linalg.svd(directions, full_matrices=True)
        axis = vt[-1] if len(singular) > 1 and singular[1] > singular[0]*.05 else fallback
        if axis @ fallback < 0:
            axis = -axis
        for b in chain:
            k = leg_ids.index(b)
            axes[k] = axis
            # Near-floor skin may be weighted to a calf/hock as well as a toe.
            # Restrict the terminal paw joint, not every bone owning sole points.
            terminal = not np.any(rig.parents == b)
            limits[k] = np.deg2rad(15 if terminal and b in group['sole_bones'] else 60)
    return axes, limits


def support_weights(planted, fps):
    """Ease sole support in/out; short toe-off contacts need not be flat."""
    weight = np.zeros(len(planted))
    ramp = max(1, round(.12*fps))
    for a, b in runs(planted):
        if b-a < 2*ramp:
            continue
        distance = np.minimum(np.arange(b-a)+1, np.arange(b-a, 0, -1))
        weight[a:b] = np.clip((distance-1)/ramp, 0, 1)
        if b == len(planted):
            weight[max(a+ramp, a):b] = 1
    return weight


def terminal_rest(centers, lowest, floor, scale, fps, views, T):
    """Require a persistent quiet suffix, low paws, and visible image evidence.

    Sliding windows measure displacement, not raw tracker jitter. A quiet suffix
    can start anywhere; there is no assumption that the last second is stationary.
    Empty / occluded observations cannot vote for a stop.
    """
    win = max(3, round(.5 * fps))
    if T < 2 * win:
        return None
    sm = gaussian_filter1d(centers, max(.06 * fps, .5), axis=0)
    quiet = np.zeros(T, bool)
    image_quiet = np.zeros(T, bool)
    for t in range(T - win + 1):
        quiet[t] = (np.linalg.norm(np.ptp(sm[t:t+win], axis=0), axis=-1).max() < .04 * scale
                    and np.max(lowest[t:t+win] - floor) < .03 * scale)
    for view in views:
        tr = np.asarray(view['tracks']); vis = np.asarray(view['visibility']) >= .5
        vis &= np.asarray(view.get('observation_mask', np.ones(vis.shape, bool)))
        fm = np.asarray(view.get('frame_map', np.arange(len(tr))))
        if not np.array_equal(fm, np.arange(T)):
            continue
        h = max(float(np.ptp(tr[0, :, 1])), 1.)
        for t in range(T - win + 1):
            good = vis[t:t+win].all(0)
            if good.sum() < 12:
                continue
            span = np.linalg.norm(np.ptp(tr[t:t+win, good], axis=0), axis=-1)
            image_quiet[t] |= np.percentile(span, 75) < .035 * h
    votes = quiet[:T-win+1] & image_quiet[:T-win+1]
    if not votes[-1]:
        return None
    start = len(votes) - 1
    while start > 0 and votes[start-1]:
        start -= 1
    return start if T - start >= win else None


def contact_plan(centers, lowest, floor, scale, fps, front, stop=None):
    """Infer stance, swing, and flight; estimate travel only from stance.

    Flights keep the takeoff belt velocity, while the recovered root supplies the
    jump arc. Unknown contact gaps add no travel. Neither case interpolates a
    future landing velocity backwards through the gap.
    """
    T, G = lowest.shape
    fwd = np.asarray(front, float)[:2]
    fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
    sm = gaussian_filter1d(centers, max(.05 * fps, .5), axis=0)
    vel = np.gradient(sm, axis=0) * fps if T > 1 else np.zeros_like(sm)
    stance = (lowest - floor < .018 * scale) & ((vel[..., :2] @ fwd) < .04 * scale)
    for g in range(G):
        for a, b in runs(stance[:, g]):
            if b-a < max(2, round(.08*fps)):
                stance[a:b, g] = False
    if stop is not None:
        stance[stop:] = True
    airborne = np.all(lowest - floor > .025 * scale, axis=1)
    stance[airborne] = False
    v = np.zeros((T, 2))
    supported = np.zeros(T, bool)
    for t in range(T-1):
        use = stance[t] & stance[t+1]
        if use.any():
            v[t] = -np.median(centers[t+1, use, :2] - centers[t, use, :2], axis=0)
            supported[t] = True
    # Smooth within supported intervals, never across a no-contact boundary.
    for a, b in runs(supported):
        v[a:b] = gaussian_filter1d(v[a:b], max(.06*fps, .5), axis=0)
    for a, b in runs(airborne):
        prior = np.flatnonzero(supported[max(0, a-round(.25*fps)):a]) + max(0, a-round(.25*fps))
        if len(prior) >= 2:
            v[a:b] = np.median(v[prior], axis=0)
    v[np.linalg.norm(v, axis=1)*fps < .025*scale] = 0
    if stop is not None:
        v[stop:] = 0
    v[-1] = 0
    offset = np.zeros((T, 3)); offset[1:, :2] = np.cumsum(v[:-1], axis=0)
    return stance, airborne, offset


def cleanup_contacts(rig, res, *, views, T, fps, out_bvh, front=None, iters=160,
                     infer_travel=True, log=None):
    from .cleanup import motion_vertices
    if T < 1 or not np.isfinite(fps) or fps <= 0 or not views or iters < 2:
        raise ValueError('Contact cleanup requires frames, positive fps, observations, and at least two iterations')
    if len(res.R_world) != T or len(res.t_root) != T:
        raise ValueError('Motion length does not match T')
    if not np.isfinite(res.R_world).all() or not np.isfinite(res.t_root).all():
        raise ValueError('Motion must be finite')
    facing = np.asarray((0, -1, 0) if front is None else front, float)
    if facing.shape != (3,) or not np.isfinite(facing).all() or np.linalg.norm(facing[:2]) < 1e-9:
        raise ValueError('Facing must be a finite vector with a horizontal component')
    front = facing
    groups = paw_groups(rig)
    scale = float(np.linalg.norm(np.ptp(rig.verts_world, axis=0)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Rig must have a finite nonzero world-space diagonal')
    floor = float(rig.verts_world[:, 2].min())
    R, trans = res.R_world, res.t_root
    stats = {'mode': 'contact', 'feet': len(groups), 'world_diagonal': scale}
    if not groups:
        return dict(R_world=R, t_all=trans, offset=np.zeros((T, 3)), stats={**stats, 'skipped': 'ambiguous sole groups'})
    verts = motion_vertices(rig, R, trans)
    centers = np.stack([verts[:, g['vert_idx']].mean(1) for g in groups], 1)
    lowest = np.stack([verts[:, g['vert_idx'], 2].min(1) for g in groups], 1)
    stop = terminal_rest(centers, lowest, floor, scale, fps, views, T)
    stance, air, offset = contact_plan(centers, lowest, floor, scale, fps,
                                       (0, -1, 0) if front is None else front, stop)
    local, root = params_from_result(rig, R, trans)
    leg_ids = sorted(set(b for g in groups for b in g['bones']))
    # A detected terminal rest constrains body/legs. Independently moving branches
    # (head, ears, tail) keep their recovered local rotations.
    held = []
    hold_frame = None
    if stop is not None:
        ancestors = set(leg_ids)
        for b in leg_ids:
            p = int(rig.parents[b])
            while p >= 0:
                ancestors.add(p); p = int(rig.parents[p])
        held = sorted(ancestors)
        blend = np.clip((np.arange(T)-stop)/max(1, round(.25*fps)), 0, 1)
        hold_frame = min(T, stop + max(1, round(.25*fps)))
        blend = blend*blend*(3-2*blend)
        target_root = np.median(root[stop:], axis=0)
        root = (1-blend[:, None])*root + blend[:, None]*target_root
        # Rotation means and shortest relative rotation avoid axis-angle wrap.
        for b in held:
            q = Rotation.from_rotvec(local[:, b])
            mean = Rotation.from_rotvec(local[stop:, b]).mean()
            local[:, b] = (q * Rotation.from_rotvec((q.inv()*mean).as_rotvec()*blend[:, None])).as_rotvec()
    base_R, base_t = fk(rig, local, root)
    seed = motion_vertices(rig, base_R, base_t)
    cam = views[0]['cams']; cam = cam[0] if isinstance(cam, list) else cam
    # Sole samples define contacts, but all leg vertices participate in collision:
    # a rotated side/top of a paw can become its lowest point during a crouch.
    ids = np.concatenate([np.r_[g['vert_idx'], g['collision_idx']] for g in groups])
    model = IKModel(rig, cam, ids, k=int((rig.weights[ids] > 0).sum(1).max()))
    fixed = torch.tensor(local, dtype=torch.float64)
    rt = torch.tensor(root, dtype=torch.float64)
    delta = torch.zeros((T, len(leg_ids), 3), dtype=torch.float64)
    # A perfectly straight vertical leg has zero first-order vertical gradient.
    # A tiny, temporally consistent bend gives the constrained solve a direction.
    bend_axis = np.cross(np.array((0, -1, 0) if front is None else front, float), [0, 0, 1.])
    bend_axis = np.linalg.solve(rig.arm_world[:3, :3], bend_axis)
    bend_axis /= max(np.linalg.norm(bend_axis), 1e-9)
    for g in groups:
        for i, b in enumerate(g['bones']):
            delta[:, leg_ids.index(b)] = torch.tensor(bend_axis * (.005 if i % 2 == 0 else -.01))
    delta.requires_grad_(True)
    axes, limits = leg_correction_axes(rig, groups, leg_ids, front)
    axes_t = torch.tensor(axes, dtype=torch.float64)
    limits_t = torch.tensor(limits, dtype=torch.float64)
    active = np.zeros(T, bool)
    targets = []; cursor = 0
    for k, g in enumerate(groups):
        vv = seed[:, g['vert_idx']]
        c = vv.mean(1); low = vv[:, :, 2].min(1)
        target = c[:, :2].copy()
        for a, b in runs(stance[:, k]):
            target[a:b] = np.median(c[a:b, :2] + offset[a:b, :2], axis=0) - offset[a:b, :2]
        active |= stance[:, k] | (low < floor)
        sl = slice(cursor, cursor + len(g['vert_idx'])); cursor = sl.stop
        collision = slice(cursor, cursor + len(g['collision_idx'])); cursor = collision.stop
        active |= seed[:, g['collision_idx'], 2].min(1) < floor
        # Edges crossing ankle/toe skinning blends expose collapse and stretching.
        edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]],
                                                   rig.faces[:, [2, 0]]]), axis=1), axis=0)
        dom = rig.weights.argmax(1)
        edges = edges[np.isin(dom[edges], g['sole_bones']).all(1)]
        lookup = {int(v): collision.start+i for i, v in enumerate(g['collision_idx'])}
        edges = np.array([e for e in edges if int(e[0]) in lookup and int(e[1]) in lookup], dtype=int).reshape(-1, 2)
        rest_lengths = np.linalg.norm(rig.verts_world[edges[:, 0]]-rig.verts_world[edges[:, 1]], axis=-1)
        edges = edges[rest_lengths > scale*1e-5]
        edge_ids = torch.tensor([[lookup[int(a)], lookup[int(b)]] for a, b in edges], dtype=torch.long).reshape(-1, 2)
        seed_lengths = np.linalg.norm(seed[:, edges[:, 0]]-seed[:, edges[:, 1]], axis=-1)
        # A minimum-height contact alone permits a paw to balance on one edge.
        # Use the terminal paw's rest sole patch to constrain its support surface,
        # excluding calf/hock skin even if it lies near the rest floor.
        terminal = [b for b in g['sole_bones'] if not np.any(rig.parents == b)]
        patch = np.flatnonzero(np.isin(dom, terminal))
        if len(patch):
            z = rig.verts_world[patch, 2]
            patch = patch[z <= z.min()+.006*scale]
        patch = np.array([i for i in patch if int(i) in lookup], dtype=int)
        patch_ids = torch.tensor([lookup[int(i)] for i in patch], dtype=torch.long)
        patch_heights = rig.verts_world[patch, 2]
        if len(patch):
            patch_heights = floor+patch_heights-patch_heights.min()
        support = support_weights(stance[:, k], fps)
        targets.append((sl, collision, torch.tensor(target), torch.tensor(stance[:, k]), torch.tensor(c),
                        edge_ids, torch.tensor(seed_lengths), patch_ids, torch.tensor(patch_heights),
                        torch.tensor(support)))
    # Never perturb confidently airborne frames just to smooth neighboring poses.
    # Let the correction ease out during swing instead of switching leg angles
    # discontinuously at the last planted frame. Flight itself stays untouched.
    movable_np = np.maximum(active.astype(float), gaussian_filter1d(active.astype(float), max(.06*fps, .5)))
    movable_np[air] = 0
    movable = torch.tensor(movable_np, dtype=torch.float64)[:, None, None]
    # Holding a sunken body's height fixed can make a grounded limb unreachable
    # without folding the paw. Let stance share a small upward body adjustment;
    # horizontal travel, body rotations and airborne frames remain constrained.
    lift = torch.tensor(np.maximum(0, np.median(floor-lowest, axis=1))/scale,
                        dtype=torch.float64, requires_grad=True)
    vertical_arm = torch.tensor(np.linalg.solve(rig.arm_world[:3, :3], [0., 0., scale]), dtype=torch.float64)
    opt = torch.optim.Adam([delta, lift], lr=.015)
    def body_correction():
        value = lift.clamp(0, .08) * movable[:, 0, 0]
        if hold_frame is not None and hold_frame < T:
            value = torch.cat([value[:hold_frame], value[hold_frame:].mean().expand(T-hold_frame)])
        return value
    def correction():
        angle = (delta * axes_t[None]).sum(-1)
        angle = limits_t * torch.tanh(angle / limits_t)
        value = angle[..., None] * axes_t[None] * movable
        if hold_frame is not None and hold_frame < T:
            # Identical planted poses share one correction, so the optimizer
            # cannot invent a new per-frame foot wobble during a held stop.
            value = torch.cat([value[:hold_frame], value[hold_frame:].mean(0, keepdim=True).expand(T-hold_frame, -1, -1)])
        return value
    def closure():
        opt.zero_grad()
        corr = correction()
        pose = fixed.clone(); pose[:, leg_ids] = fixed[:, leg_ids] + corr
        height = body_correction()
        _, v, _, _ = model(pose, rt + height[:, None]*vertical_arm)
        loss = .03 * delta.square().mean() + 5*height.square().mean()
        if T > 2:
            loss = loss + 2*(corr[2:]-2*corr[1:-1]+corr[:-2]).square().mean()
            loss = loss + 200*(height[2:]-2*height[1:-1]+height[:-2]).square().mean()
        for sl, collision, target, planted, prior, edge_ids, seed_lengths, patch_ids, patch_heights, support in targets:
            foot = v[:, sl]; c = foot.mean(1); low = foot[:, :, 2].min(1).values
            collision_low = v[:, collision, 2].min(1).values
            loss = loss + 20000 * (torch.relu(floor + .0005*scale - collision_low)/scale).square().mean()
            # Preserve horizontal swing, and put only planted soles on the floor.
            loss = loss + 20*((c[:, :2]-prior[:, :2])/scale).square().mean()
            if len(edge_ids):
                lengths = (v[:, edge_ids[:, 0]]-v[:, edge_ids[:, 1]]).norm(dim=-1)
                relative = lengths / seed_lengths.clamp_min(scale*1e-5)
                strain = torch.relu((relative-1).abs()-.03).square()
                # Localized ankle/toe collapse must not disappear in the average
                # over a large, mostly undeformed paw surface.
                worst = strain.topk(max(1, int(np.ceil(strain.shape[1]*.1))), dim=1).values
                loss = loss + 10*strain.mean() + 10*worst.mean()
            if planted.any():
                loss = loss + 1000*((c[planted, :2]-target[planted])/scale).square().mean()
                loss = loss + 2000*((low[planted]-floor)/scale).square().mean()
            if len(patch_ids) >= 3 and support.sum() > 0:
                residual = ((v[:, patch_ids, 2]-patch_heights)/scale).square().mean(1)
                loss = loss + 1000*(residual*support).sum()/support.sum()
        loss.backward()
        return loss
    if active.any():
        for _ in range(iters // 2):
            closure(); opt.step()
        opt = torch.optim.LBFGS([delta, lift], lr=.8, max_iter=iters-iters//2, line_search_fn='strong_wolfe',
                                tolerance_grad=1e-8, tolerance_change=1e-11)
        opt.step(closure)
    local[:, leg_ids] += correction().detach().numpy()
    body_lift = body_correction().detach().numpy()
    root += body_lift[:, None] * vertical_arm.numpy()
    R, trans = fk(rig, local, root)
    final = motion_vertices(rig, R, trans)
    stats.update(stop_start_frame=stop, stop_start_seconds=None if stop is None else stop/fps,
                 hold_frame=hold_frame,
                 held_bones=held, leg_bones=leg_ids, stance_fraction=float(stance.mean()),
                 correction_axes=axes.tolist(), correction_limits_degrees=np.rad2deg(limits).tolist(),
                 body_lift_max_pct_diag=float(body_lift.max()*100),
                 airborne_frames=np.flatnonzero(air).tolist(),
                 travel_diag=float(np.linalg.norm(offset[-1])/scale),
                 min_clearance_pct_diag=float((final[:, ids, 2].min()-floor)/scale*100),
                 contact_intervals=[runs(stance[:, k]) for k in range(len(groups))])
    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    bvh.write(build_bvh(rig, R, trans, fps), out_bvh)
    if log:
        log(f'contact cleanup: {len(groups)} paws; rest at {stats["stop_start_seconds"]}; floor {stats["min_clearance_pct_diag"]:.3f}%')
    # Disabling travel affects the delivered trajectory, not the treadmill-space
    # anchors. This allows comparison against an authored in-place walk.
    arm_offset = (offset if infer_travel else np.zeros_like(offset)) @ np.linalg.inv(rig.arm_world[:3, :3]).T
    return dict(R_world=R, t_all=trans+arm_offset[:, None], offset=arm_offset, stats=stats)
