"""Resume the eight remaining extractions after the wrapper-interface repair."""
from pathlib import Path
import hashlib,json,shutil,tarfile
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_turn_hop_decoder_control';A=P.with_name(P.name+'_attempt1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert not (P/'remote-job.json').exists()
 seed=A/'recovery';r=json.loads((seed/'run-record.json').read_text());assert all(x['passed'] for x in r['replay'].values())
 (P/'replayseed').mkdir()
 for n in ['run-record.json','meshes','fields']:
  src=seed/n;dest=P/'replayseed'/n
  if src.is_dir():shutil.copytree(src,dest)
  else:shutil.copy2(src,dest)
 shutil.copytree(A/'startup-attempt1',P/'startup-attempt1')
 shutil.copy2(A/'gpu-stop.json',P/'first-worker-gpu-stop.json')
 pr=json.loads((P/'protocol.json').read_text());pr['technical_recovery']='Initialize flash-processor state then explicitly select standard attention. Reuse two exact completed replays; run only eight remaining extractions. Original failed worker/protocol/logs preserved in sibling attempt1 directory.'
 for p in (P/'replayseed').rglob('*'):
  if p.is_file():pr['input_hashes'][str(p.relative_to(P))]=sha(p)
 pr['frozen_inputs'].update({str((A/n).relative_to(R)):sha(A/n) for n in ['protocol.json','worker.py','gpu-stop.json','failure-traceback.txt']})
 (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
 with tarfile.open(P/'input.tar.gz','w:gz') as t:
  for n in ['input','worker.py','protocol.json','replayseed']:t.add(P/n,arcname=n)
 print('Reusing two verified replays; eight extractions remain.')
if __name__=='__main__':main()
