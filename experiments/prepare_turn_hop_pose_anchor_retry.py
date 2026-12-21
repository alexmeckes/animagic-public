"""Preserve the dtype-guard failure and reuse its passed conversion/control."""
import json
import shutil
import tarfile
from prepare_turn_hop_pose_anchor import R, P, sha, main as prepare


def main():
    old = P.with_name(P.name+'_attempt1')
    assert not old.exists()
    assert json.loads((P/'gpu-stop.json').read_text())['status']=='EXITED'
    assert json.loads((P/'run-record.json').read_text())['status']=='failed'
    assert 'assert all(th(new_items[i])==original_hashes[i]' in (P/'failure-traceback.txt').read_text()
    assert json.loads((P/'stage1-control.json').read_text())['max_absolute_error']==0
    with tarfile.open(P/'partial-recovery.tar.gz') as tar:
        # Read one named regular file; do not extract arbitrary archive paths.
        member = tar.getmember('./encoded17.pt')
        assert member.isfile()
        (P/'encoded17.pt').write_bytes(tar.extractfile(member).read())
    P.rename(old)
    prepare()
    (P/'resume').mkdir()
    for name in ['encoded17.pt','anchor-gate.json','roundtrip17.npz','vae-loading.json','stage1-control.json']:
        shutil.copy2(old/name, P/'resume'/name)
    pr = json.loads((P/'protocol.json').read_text())
    pr['reuse_preflight'] = True
    pr['operational_retry'] = 'Attempt1 completed conversion and all3StageI windows but stopped at a dtype-sensitive hash guard before saving the candidate. Numeric baseline replay error was0; stacking float16 opening with float32 remaining latents promoted storage. Correct only validation/serialization, preserve original known items verbatim, and checkpoint candidate windows. No seeds, geometry, conditioning or thresholds change.'
    pr['budget'] = 'One technical retry after archived dtype-guard failure; reuse encoded pose and zero-error StageI baseline control. At most2 repeated candidate windows,15spatial readouts,2StageII decodes;2100s cap. No parameter sweep.'
    for name in ['protocol.json','run-record.json','stage1-control.json','gpu-stop.json','failure-traceback.txt']:
        pr['frozen_inputs'][str((old/name).relative_to(R))] = sha(old/name)
    for p in (P/'resume').iterdir():
        pr['input_hashes'][str(p.relative_to(P))] = sha(p)
        pr['frozen_inputs'][str((old/p.name).relative_to(R))] = sha(old/p.name)
    (P/'protocol.json').write_text(json.dumps(pr,indent=2)+'\n')
    with tarfile.open(P/'input.tar.gz','w:gz') as tar:
        for name in ['protocol.json','worker.py','turn_hop_pose_anchor_geometry.py','aligned17.npz','alignment.json','checkpoint','baseline','input','resume']:
            tar.add(P/name,arcname=name)
    print('Archived failed attempt; prepared one unchanged-settings recovery with passed preflight reused.')


if __name__=='__main__':
    main()
