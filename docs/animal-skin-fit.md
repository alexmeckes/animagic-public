# Reusable animal dense-to-SkinTokens fit

`python -m animagic.animal_skin_fit` is the local joint-fit stage between a
reviewed original-topology dense candidate and skeletal export. That candidate
may come from video-only recovery plus transfer or verified native mesh input.
The fitter keeps the SkinTokens
skeleton, bone lengths, rest mesh and skin weights fixed. It optimizes per-frame
joint rotations and root translation against the dense surface.
It does not infer hoof contact, repair the bind, create a loop or export a GLB.

The input contract is a `rig-data.npz` from the SkinTokens export, the original
mesh NPZ (`vertices`), and a dense candidate NPZ (`vertices` shaped frames ×
original vertices × 3, plus `fps`). Rest positions must register within the
profile's explicit tolerance. Coincident seam copies must have the same dense
trajectory; the command stops if they diverge. Bone parents must precede their
children, and weights must be normalized. Frame zero is fixed to the rest pose,
so the dense opening must match that pose within its declared tolerance. The
profile may select all frames or a consecutive prefix starting at zero. Sparse
selection is rejected: its `fps` would otherwise misstate export timing.

For the saved boar, reproduce the joint fit **in a new, absent output directory**:

```sh
.venv/bin/python -m animagic.animal_skin_fit \
  --profile profiles/animal_skin_fit/boar_walk.json \
  --rig experiments/out/boar_walk/skintokens/rig-data.npz \
  --dense experiments/out/boar_walk/dense/candidate.npz \
  --original experiments/out/boar_walk/original-mesh.npz \
  --output /tmp/animagic-boar-reusable-fit
```

The command refuses to overwrite an existing output path. It writes compatible
`motion.npz` (`R`, `position`, `angles`, `root`, `frames`, `fps`), `evaluated.npz`
(`vertices`, `target`, `faces`, `frames`, `fps`) and `metrics.json`. The saved
boar profile names **every** bone's XYZ angle limits; missing or extra names
fail before optimization. Sampling seed, anatomical sampling region, separate
diagnostic region, correspondence tolerances, solver and regularizers are all
declared in the profile. These boar thresholds were chosen on the development
case and are not defaults for another animal.

A fresh local boar replay produced zero numeric difference in every motion and
evaluated array against `experiments/out/boar_walk/fit/`, with unchanged
all-surface p95 error of 0.0227727482 body heights. The module also reports
a p95 of 0.0241470619 on vertices excluded from the fitting sample. That is a
**spatial holdout against the same inferred clip**, not independent motion truth
or evidence of first-pass generalization. The fit record explicitly leaves
contact unevaluated. The separate [local hoof-support trial](reviews/boar-contact-local-fit.md)
failed its source-visible hoof comparison, so it is not a promoted contact
stage or reason to change this frozen fit.

The unchanged module also completed a [saved dog-trot development
regression](reviews/dog-reusable-animal-fit-regression.md) using a separate
31-bone profile and no GPU work. Rest/seam registration passed, but its 3.40%
body-height surface p95 still misses the dog's existing 3% gate. This shows the
same code can run on a second saved animal; it does not establish visual quality
or held-out first-pass success.

For each new animal, record a profile with exact bone names and
anatomy-appropriate limits and regions, then run this same module without
changing its code. Review the dense recovery first; a good numeric fit to a
broken target is still a broken animation. Check motion and skin locally, then
test the exported rig in Godot at keys and intervening times under the
[skeletal delivery checks](skeletal-delivery.md). Keep the source-aligned clip
and any authored gameplay loop as separate outputs.
