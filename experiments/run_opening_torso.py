from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments'))
import salvage_opening_reference as trial
from animagic.rig import load_rig
from animagic.opening_pose import recover
OUT=ROOT/'experiments/out/salvage_opening_torso';OLD=trial.OUT
OUT.mkdir(exist_ok=False)
p=json.loads((OLD/'opening-profile.json').read_text());p['other_release_end']=16
p['assumptions'] += ['Torso reference releases byframe32; root and other bone orientations release byframe16 to preserve the source step. Whole-body FK still couples joint positions.']
trial.save(OUT/'opening-profile.json',p)
config=json.loads((OLD/'mocap.json').read_text());config['opening_pose']=str(OUT/'opening-profile.json');trial.save(OUT/'mocap.json',config)
shutil.copy2(OLD/'measurements.json',OUT/'measurements.json')
trial.save(OUT/'protocol.json',dict(hypothesis='Keep opening reference and core posture release, shorten noncore/root release to frame16 because full-body release suppressed source step.',
 budget='One deterministic followup, no fitting sweep or inference rerun. Frozen full-body release is retained as comparison.',
 acceptance='Same opening gates, later motion unchanged, improve frame15 source error over full-body blend without losing original posture.',profile=p))
s=json.loads((OLD/'result.json').read_text());old=json.loads((Path(s['dir'])/'manifest.json').read_text())
result=recover(load_rig(trial.RIG),trial.RIG,old['stages']['recover']['outputs']['motion'],OUT/'opening-profile.json',OUT/'precheck')
trial.OUT=OUT;trial.BASE=OLD;trial.CONCEPT='Natural fall opening torso reference'
# BASE needs the already completed summary, not a new inference setup.
shutil.copy2(OLD/'result.json',OLD/'final-result.json')
trial.run()
