"""Bind the posture review to verified motion, scripts and fully decoded media."""
from pathlib import Path
import sys,json
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.salvage_walk_posture_fit import OUT,BASE
from experiments.salvage_goofy_fall import sha,dump

def main():
 for p,h in json.loads((OUT/'protocol.json').read_text())['hashes'].items():assert sha(ROOT/p)==h,p
 assert sha(BASE/'candidate.npz')==sha(OUT/'baseline.npz')
 media={}
 for p in sorted(OUT.glob('*.mp4')):
  cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);frames=0;size=None
  while True:
   ok,im=cap.read()
   if not ok:break
   frames+=1;size=list(im.shape[:2][::-1])
  cap.release();assert frames==64 and abs(fps-(6.4 if '-slow' in p.stem else 12.8))<1e-6
  media[p.name]=dict(frames=frames,fps=fps,seconds=frames/fps,size=size,sha256=sha(p))
 dump(OUT/'media-validation.json',media)
 paths=[p for p in OUT.iterdir()if p.is_file()and p.suffix in ['.npz','.json','.jpg','.mp4']and p.name not in ['review-hashes.json','summary.json']]
 paths += [ROOT/'experiments'/f'{prefix}salvage_walk_posture_fit.py' for prefix in ['', 'render_', 'review_', 'audit_', 'finalize_']]
 paths += [ROOT/'experiments/salvage_landmark_fall.py',ROOT/'experiments/salvage_h3_region_fit.py',ROOT/'animagic/stages/ik.py',ROOT/'animagic/camera.py',ROOT/'animagic/rig.py',BASE/'rig_data.npz',BASE/'rigged.glb']
 dump(OUT/'review-hashes.json',{str(p.relative_to(ROOT)):sha(p)for p in paths})
 dump(OUT/'summary.json',dict(technical_status='passed_scoped_checks',status='needs_review',export=False,reviewer='Codex agent',user_acceptance=False,improvement='Substantially reduced persistent waist tilt and temporal torso rotation; better source head alignment and torso/neck strain.',regressions=['Far-hand source correspondence worsens','Shoulder edge compression worsens, including between frames','Worst conservative arm/body slab margin worsens; slab is not a collision detector'],limits=['Pelvis and legs fixed as support boundary; no new pelvis or leg optimization','Single-character local post-inference experiment, no new GPU run or default promotion','No exact 3D source truth or mass-weighted dynamic balance verification','Normal/slow videos fully decoded; visual inspection used phase and dense frame sheets, not continuous-playback observation','No animated export, engine or loop qualification'],review='docs/reviews/salvage-walk-posture-fit.md'))
 print(json.dumps(media,indent=2))
if __name__=='__main__':main()
