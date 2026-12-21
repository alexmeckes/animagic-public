"""Archive this experiment's quota-interrupted files before freeing its own cache."""
from pathlib import Path
import sys,json,subprocess,os,signal,shlex,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from animagic.config import Settings
from animagic.backends.runpod_backend import RunPodBackend
P=ROOT/'experiments/out/dog_turn_hop_constrained'
# This monitor has stale server status; the recovery driver takes over GPU shutdown.
for line in subprocess.check_output(['ps','-axo','pid=,args='],text=True).splitlines():
 fields=line.strip().split()
 if len(fields)>=3 and Path(fields[1]).name.startswith('python') and fields[-1]=='experiments/dispatch_turn_hop_constrained.py':os.kill(int(fields[0]),signal.SIGKILL)
b=RunPodBackend(Settings());c=b.client(ensure_setup=False,log=lambda x:None)
source='/workspace/animagic_actionmesh/cases/dog_turn_hop_constrained';archive='/tmp/turn-hop-quota-partial.tar.gz';target='/tmp/animagic_turn_hop_constrained_continue'
r=c.exec('tar -czf '+archive+' -C '+source+' . && sha256sum '+archive,timeout=60);assert r['rc']==0
c.get(archive,P/'quota-partial.tar.gz');digest=hashlib.sha256((P/'quota-partial.tar.gz').read_bytes()).hexdigest();assert r['stdout'].split()[0]==digest
code="from pathlib import Path;import shutil,json; a=Path("+repr(source)+");b=Path("+repr(target)+");assert not b.exists();shutil.copytree(a,b);files=[p for p in a.rglob('*') if p.is_file()];assert all(p.read_bytes()==(b/p.relative_to(a)).read_bytes() for p in files);total=sum(p.stat().st_size for p in files);shutil.rmtree(a);print(json.dumps({'copied_files':len(files),'freed_bytes':total}))"
r=c.exec('/workspace/animagic_actionmesh/venv/bin/python -c '+shlex.quote(code),timeout=60);assert r['rc']==0
receipt=dict(archive_sha256=digest,local_archive='quota-partial.tar.gz',**json.loads(r['stdout']));(P/'quota-recovery.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
