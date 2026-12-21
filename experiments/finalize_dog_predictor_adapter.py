"""Seal the inspected bounded pilot; execution success never approves geometry."""
from pathlib import Path
import hashlib,json,datetime
from PIL import Image,ImageDraw
from package_dog_predictor_adapter import font,place
R=Path(__file__).resolve().parents[1];P=R/'experiments/out/dog_predictor_adapter';A=P.with_name(P.name+'_preflight_raw');B=R/'experiments/out/dog_turn_hop_stage1_overlap'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
assert json.loads((P/'validation.json').read_text())['status']=='passed'
run=json.loads((P/'run-record.json').read_text());assert run['optimizer_steps']==64
im=Image.new('RGB',(1500,550),'#e7edf4');d=ImageDraw.Draw(im);d.rectangle((0,0,1500,100),fill='#14283b');d.text((20,14),'Dog hop: small predictor adapter did not repair the shape',font=font(32,True),fill='white');d.text((20,59),'Frame17 | opposing side view | same camera and decoder for both meshes',font=font(24),fill='#c0d3e6')
for j,(label,p) in enumerate([('AI VIDEO',P/'input/ai/0017.png'),('ORIGINAL RECOVERY',B/'render-independent-minus_x/0017.png'),('AFTER 64 TRAINING STEPS',P/'render-candidate-minus_x/0017.png')]):
 d.text((j*500+15,118),label,font=font(25,True),fill='#14283b');place(im,p,(j*500+5,160,490,325))
d.text((20,508),'Static mesh diagnostics. Rejected before tracking or transfer to the SkinTokens rig.',font=font(24),fill='#6b4e2d');im.save(P/'comparison.jpg',quality=95)
reviewed=list(P.glob('review-candidate-*.jpg'))+list(P.glob('review-preflight-*.jpg'))+[P/n for n in ['comparison.jpg','measurements.json','analytic-grid-control.json','roundtrip-gates.json','validation.json']]
review=dict(status='rejected',reviewer='Codex agent',user_acceptance=None,date=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='All five corrected known preflight poses and eight candidate AI poses in x, minus_x and quarter views. Static shape diagnostics, not animation or engine review.',observations=['Known encode/decode shapes preserve visible limbs, torso, ears and tail after analytically verified grid-coordinate correction. Original raw numeric rejection retained separately.','AI jump frames16–19 retain rough surfaces and damaged limb shapes; frame17 remains visibly broken. Small local changes do not restore anatomy.','Later frames20–23 retain rough surfaces and detached patches; frame22 main-component area fraction worsens from0.9634 to0.9523.','Same-motion reserved-camera flow loss improves3.77%, which does not waive failed shape review.'],decision='Reject adapter as a repair; retain coordinate mapping control, fixed paired-data identities, frozen-weight and replay checks. No production adapter, tracking, rig fit or export.',reviewed_artifact_hashes={str(p.relative_to(P)):sha(p) for p in reviewed})
write(P/'visual-review.json',review)
files=[p for p in P.rglob('*') if p.is_file() and p.name not in ['workflow-review.json','input.tar.gz'] and '__pycache__' not in p.parts]
write(P/'workflow-review.json',dict(summary=dict(technical_status='passed',status='rejected',export=False),reviewer='Codex agent',user_acceptance=None,baseline_rejection_preserved=True,default_promotion=False,representation='Five known preflight shapes and eight changed independent AI shapes. No tracked or skeletal animation. SkinTokens remains intended delivery rig.',services=dict(original_encoder_calls=31,resumed_encoder_calls=0,optimizer_steps=64,stage1_windows=2,stage2_calls=0,skintokens_calls=0,rig_fits=0,gpu_stop=json.loads((P/'gpu-stop.json').read_text()),preflight_gpu_stop=json.loads((A/'gpu-stop.json').read_text())),visual_review=review,artifact_hashes={str(p.relative_to(P)):sha(p) for p in files}))
print('Rejected adapter review sealed; all controls retained.')
