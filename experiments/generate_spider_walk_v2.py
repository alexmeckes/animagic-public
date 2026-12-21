"""One bounded source replacement after explicit rejection; never overwrite v1."""
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from experiments import fresh_dog_actionmesh as api
from animagic.config import Settings
import fal_client
P=R/'experiments/out/spider_walk_v2';OLD=R/'experiments/out/spider_walk';api.OUT=P
PROMPT='The same low-poly spider walks naturally forward across the floor, moving toward the bottom of the image by about half its total leg span over five seconds. A calm, continuous purposeful spider crawl from the first second to the last. Short, low, coordinated alternating steps: several feet remain firmly planted while the other feet skim just above the floor, step forward, and plant. Planted tips stay in the same place on the floor as the body advances over them. Every leg participates in repeated steps. The body stays low and level, the head keeps the same direction, and the abdomen follows steadily. Natural arthropod locomotion, with flexible articulated knees and small foot excursions. Preserve exactly eight legs and the original faceted orange and plum character. Locked overhead-oblique camera and stationary floor grid; entire body and every foot remain inside the frame. One continuous shot at normal speed.'
NEGATIVE='walking in place, leg waving, dancing, high knees, standing still, floating feet, skating, hovering, hopping, bouncing, turning, spinning, moving camera, zoom, morphing limbs, missing legs, extra legs, merged legs, giant strides, cuts'
def main():
 P.mkdir(exist_ok=True)
 rejection=dict(reviewer='user',decision='rejected_source',quote='thats not a very good walking ai video to be honest, i think we need a different one',source_sha256=api.sha(OLD/'source.mp4'),consequence='Do not reuse v1 source for further recovery; retain previous artifacts as rejected-source diagnostics.')
 api.save(OLD/'user-source-rejection.json',rejection)
 reference=P/'source-reference.png'
 api.save(P/'protocol.json',dict(status='source_generation',stage='AI source replacement only; no GPU recovery or re-rigging this turn',character='Same low-poly spider and preserved SkinTokens rig',baseline_rejection=rejection,hypothesis='Explicit forward travel over a visible stationary floor gives a concrete support phase, replacing the rejected stationary leg waving. Wider framing allows travel.',prompt=PROMPT,negative_prompt=NEGATIVE,endpoint=api.VIDEO,budget='One five-second generation. Review source before any new motion recovery.',reference_sha256=api.sha(reference),criteria=['Visible repeated coordinated small steps across the entire clip','Grounded support and believable forward travel instead of waving or skating','Eight persistent legs, unchanged character and heading','Fixed camera, complete silhouette and no cuts'],unknowns=['True 3D floor contact cannot be established from a single image view.','Prompted alternating gait is an intention, not a guarantee.']))
 client=fal_client.SyncClient(key=Settings().fal_key);up=P/'source-upload.json'
 if up.exists():
  a=json.loads(up.read_text());assert a['sha256']==api.sha(reference);url=a['url']
 else:
  url=client.upload_file(str(reference));api.save(up,dict(url=url,sha256=api.sha(reference)))
 result=api.request(api.VIDEO,dict(start_image_url=url,prompt=PROMPT,negative_prompt=NEGATIVE,duration='5',generate_audio=False),'video')
 api.download(result['video']['url'],P/'source.mp4');api.save(P/'video-provenance.json',dict(sha256=api.sha(P/'source.mp4'),reference_sha256=api.sha(reference)));print('SOURCE_REPLACEMENT_SAVED',flush=True)
if __name__=='__main__':main()
