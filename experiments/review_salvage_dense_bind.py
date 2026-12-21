"""Build a same-camera comparison from actual baseline/candidate GLB renders."""
from experiments.exp_salvage_dense_bind import OUT, BASE
from experiments.review_salvage_seam_compression import compare

if __name__ == '__main__':
    compare('comparison', [BASE/'raw_four/animation/retained_mesh/review',
            OUT/'anchored_top4/animation/retained_mesh/review'],
            ['Raw / top four', 'Anchored bind / top four'], out_dir=OUT)
