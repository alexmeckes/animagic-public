"""Dense-versus-four LBS preview; explicitly untextured and not an engine export."""
from experiments import render_salvage_skintokens as renderer
from experiments.evaluate_skintokens_conditioned import OUT

if __name__=='__main__':
    folder=OUT/'dense_review';folder.mkdir(exist_ok=True)
    names=['existing_dense','conditioned_dense','existing_top4','conditioned_top4']
    for name in ['evaluation_reference.npz',*names]:
        target=(OUT/name).resolve();link=folder/name
        if link.exists():
            if link.resolve()!=target:raise RuntimeError('Review source mismatch')
        else:link.symlink_to(target,target_is_directory=target.is_dir())
    renderer.OUT=folder;renderer.NAMES=names;renderer.main()
