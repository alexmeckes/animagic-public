"""Actual GLB comparison; controls share the returned conditioned skeleton."""
from experiments.evaluate_skintokens_conditioned import OUT
from experiments.review_salvage_seam_compression import compare

if __name__ == '__main__':
    compare('comparison', [OUT/'existing_top4/animation/retained_mesh/review',
            OUT/'conditioned_top4/animation/retained_mesh/review'],
            ['Existing weights / same skeleton', 'SkinTokens / supplied skeleton'], out_dir=OUT)
