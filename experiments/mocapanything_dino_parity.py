"""Check image-encoder precision against CPU and supplied official feature tensors.

Requires the pinned assets prepared by the MoCapAnything official-example trial.
This check is independent of motion inference and uses a fixed processed image.
"""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor,Dinov2Model

OUT=Path(__file__).resolve().parents[1]/'experiments/out/salvage_mocapanything'


def main():
    torch.set_num_threads(6)
    proc=AutoImageProcessor.from_pretrained(str(OUT/'models/dino'),use_fast=False,local_files_only=True)
    pixels=proc(Image.open(OUT/'official/input_crop0.png'),return_tensors='pt').pixel_values
    model=Dinov2Model.from_pretrained(str(OUT/'models/dino'),local_files_only=True).eval()
    with torch.inference_mode():
        cpu=model(pixels).last_hidden_state.numpy()[0]
        model=model.to('mps')
        mps=model(pixels.to('mps')).last_hidden_state.cpu().numpy()[0]
    # Keep the failed executed fp16 path as immutable negative evidence.
    half=np.load(OUT/'official/features.npz')['image_embed'][0]
    ref=np.load(OUT/'official/data/zoo1030/npz_train_image_only/Hamster#Hamster-RollAttack/y60.npz')['image_embed'][0]
    def measure(a,b):
        a=a.astype('float32');b=b.astype('float32')  # avoid float16 norm overflow
        return dict(mae=float(abs(a-b).mean()),max_error=float(abs(a-b).max()),
                    cosine=float(np.dot(a.ravel(),b.ravel())/(np.linalg.norm(a)*np.linalg.norm(b))))
    report=dict(cpu_vs_mps_half=measure(cpu,half),cpu_vs_mps_float=measure(cpu,mps),
                cpu_vs_reference=measure(cpu,ref),mps_float_vs_reference=measure(mps,ref))
    # Precision gate, not an animation quality gate; source video is compressed,
    # so its feature match to the stored render is approximate rather than exact.
    report['passed']=report['cpu_vs_mps_float']['max_error']<.001 and report['mps_float_vs_reference']['cosine']>.99
    (OUT/'official/dino_parity_recheck.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert report['passed'], 'Image encoder fails precision/reference preflight'


if __name__=='__main__':main()
