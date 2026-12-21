"""Check package file presence after interrupted GPU environment installation.

RECORD membership catches missing files, not altered/truncated contents. Runtime
CUDA/model/renderer checks remain separate. No learned inference is performed.
"""
from pathlib import Path
import csv
import json
import os
import time

ROOT=Path('/workspace/animagic_sam_body4d')
site=ROOT/'venv/lib/python3.12/site-packages'
start=time.time()
actual=set()
for base,dirs,files in os.walk(site):
    for name in files:
        actual.add(os.path.relpath(os.path.join(base,name),site))
missing={}
for record in site.glob('*.dist-info/RECORD'):
    with record.open() as source:
        for row in csv.reader(source):
            if row and not row[0].startswith('../') and row[0] not in actual:
                missing.setdefault(record.parent.name,[]).append(row[0])
report=dict(seconds=time.time()-start,files_seen=len(actual),missing=missing,
            scope='Installed RECORD file presence only; scripts outside site-packages and content hashes not checked.')
(ROOT/'installed-file-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(seconds=report['seconds'],files_seen=len(actual),missing_counts={k:len(v) for k,v in missing.items()})),flush=True)
raise SystemExit(1 if missing else 0)
