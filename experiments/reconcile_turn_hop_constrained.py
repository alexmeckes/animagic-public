"""Read interrupted worker state before deciding whether continuation is possible."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
P=ROOT/'experiments/out/dog_turn_hop_constrained';CASE='/tmp/animagic_turn_hop_constrained'
b=RunPodBackend(Settings());p=b.find_pod();assert p and p['desiredStatus']=='EXITED'
try:
 b.up(wait_setup=False);c=b.client(ensure_setup=False)
 code="from pathlib import Path; import json,hashlib; p=Path('/tmp/animagic_turn_hop_constrained'); print(json.dumps({'exists':p.exists(),'files':{str(f.relative_to(p)):f.stat().st_size for f in p.rglob('*') if f.is_file()},'status':json.loads((p/'run-record.json').read_text()) if (p/'run-record.json').exists() else None}))"
 result=c.exec('/workspace/animagic_actionmesh/venv/bin/python -c '+__import__('shlex').quote(code),timeout=30)
 assert result['rc']==0
 state=json.loads(result['stdout']);(P/'reconciliation.json').write_text(json.dumps(state,indent=2)+'\n')
 print('Saved case exists:',state['exists'],'files:',len(state['files']),'last status:',state['status']['status'] if state['status'] else None,flush=True)
 print('Completed windows:',[(w['branch'],w['window']) for w in (state['status'] or {}).get('windows',[])],flush=True)
 # Leave this already-authorized session available for immediate continuation.
 (P/'recovery-session.json').write_text(json.dumps({'pod':p['id'],'started':time.time(),'status':'resumed_for_reconciliation'},indent=2)+'\n')
except Exception:
 b.rp.stop_pod(p['id']);raise
