"""Resume the boar's frozen raw ActionMesh test using the existing dispatcher."""
from pathlib import Path
import os
import runpy

ROOT = Path(__file__).resolve().parents[1]
os.environ['ANIMAGIC_SPIDER_CASE'] = str(ROOT / 'experiments/out/boar_walk')
os.environ['ANIMAGIC_SPIDER_REMOTE_CASE'] = '/workspace/animagic/cases/boar_walk/actionmesh'
runpy.run_path(str(ROOT / 'experiments/dispatch_spider_actionmesh.py'), run_name='__main__')
