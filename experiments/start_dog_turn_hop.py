"""One fresh same-dog turn/hop source; saved request IDs prevent duplicate submission."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import fresh_dog_actionmesh as api
from animagic.config import Settings
import fal_client
OUT=ROOT/'experiments/out/dog_actionmesh_turn_hop'
def main():
 api.OUT=OUT;protocol=json.loads((OUT/'protocol.json').read_text());client=fal_client.SyncClient(key=Settings().fal_key);up=OUT/'source-upload.json'
 if up.exists():url=json.loads(up.read_text())['url']
 else:
  url=client.upload_file(str(OUT/'source-reference.png'));api.save(up,dict(url=url,sha256=api.sha(OUT/'source-reference.png')))
 res=api.request(api.VIDEO,dict(start_image_url=url,prompt=protocol['source_prompt'],duration='5',generate_audio=False),'video')
 api.download(res['video']['url'],OUT/'source.mp4');api.save(OUT/'video-provenance.json',dict(endpoint=api.VIDEO,sha256=api.sha(OUT/'source.mp4'),reference_sha256=api.sha(OUT/'source-reference.png')));print('TURN_HOP_SOURCE_SAVED',flush=True)
if __name__=='__main__':main()
