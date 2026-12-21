"""Serialize human/agent-authored hurdle observations with exact native-frame coverage.

Read a case source-review.json containing scoped_checks; never invent observations.
"""
from pathlib import Path
import argparse,json
from animagic.source_coverage import evaluate,file_hash
ROOT=Path(__file__).resolve().parents[1]
def artifact(p):return {'path':str(p.relative_to(ROOT)),'sha256':file_hash(p)}
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['hurdle','hurdle_endframe'],required=True);args=parser.parse_args()
 out=ROOT/f'experiments/out/dog_actionmesh_{args.case}';review=json.loads((out/'source-review.json').read_text());index=json.loads((out/'native-source-review-index.json').read_text());source=artifact(out/'source.mp4');assert source['sha256']==review['source_sha256']==index['source_sha256'];records={}
 for check in review['scoped_checks']:
  contract=dict(requirement=check['id'],scope='visible_source_2d',method='ordered_frames',source=source,fps=[24,1],frame_count=121,required_frames=check['frames'],interval_mode='every_frame',channels=check['required_channels'])
  evidence=[artifact(out/n) for n,frames in index['sheets'].items() if set(frames)&set(check['frames'])]
  entry={k:contract[k] for k in ['requirement','scope','method','source','fps']}
  entry.update(reviewer=review['reviewer'],observation=check['observation'],frames=check['frames'],channels=check['reviewed_channels'],evidence=evidence)
  document=dict(contract=contract,reviews=[entry],raw_verdict=check['verdict'],verdict_origin='Codex visual review, no TypeSafe call')
  records[check['id']]=dict(document=document,result=evaluate(document,ROOT))
 path=out/'source-coverage.json';assert not path.exists();path.write_text(json.dumps(records,indent=2)+'\n')
 print({k:v['result']['effective_verdict'] for k,v in records.items()})
if __name__=='__main__':main()
