"""Use the existing web API for test->generation;leave failed maps for the user."""
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request,urlopen

ROOT=Path('/home/sdu/MPT')
RUN=ROOT/'simulation/diagnostics/forest_yaw_v5_generation_20261104'


def api(path,body=None):
    request=Request('http://127.0.0.1:8767'+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type':'application/json'})
    with urlopen(request,timeout=30) as response:return json.load(response)


def save(state,**values):
    if 'status' in values and 'reason' not in values:
        state.pop('reason',None)
    state.update(values,updated_local=datetime.now().astimezone().isoformat())
    (RUN/'STATE.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n')


def main():
    config=json.loads((RUN/'RUN_CONFIG.json').read_text());output=Path(config['output'])
    body=dict(manifest_path=config['canonical_manifest'],output_dir=str(output),
        train_paths=100,val_paths=10,workers=4,ros_port=11412,only_filled_slots=False)
    previous=RUN/'STATE.json'
    state=json.loads(previous.read_text()) if previous.exists() else {}
    test_filled_only=state.get('status')=='awaiting_manual_map_review'
    output.mkdir(parents=True,exist_ok=True)
    (output/'GENERATION_CONFIG.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    for test in [True,False]:
        if test and state.get('status') in ['generating','completed','verifying']:
            continue
        body['test_generation']=test
        body['only_filled_slots']=bool(test and test_filled_only)
        phase='testing' if test else 'generating'
        existing={j['id']:j for j in api('/api/jobs')}
        if state.get('status')==phase and state.get('job_id') in existing:
            job=existing[state['job_id']]
        else:
            job=api('/api/generate-dataset',body)
        save(state,status='testing' if test else 'generating',job_id=job['id'],log_path=job['log_path'])
        print(json.dumps(state,ensure_ascii=False),flush=True)
        while True:
            current=next(j for j in api('/api/jobs') if j['id']==job['id'])
            if not current['running']:break
            time.sleep(10)
        if current['returncode']!=0:
            save(state,status='job_failed',returncode=current['returncode'],tail=current['tail'])
            raise RuntimeError('Generation job failed;see web log')
        counts={split:dict(maps=len(list((output/split).glob('env*/map.p'))),
            paths=len(list((output/split).glob('env*/path_*.p'))),
            returned=len(list((output/split).glob('env*/needs_return.json')))) for split in ['train','val']}
        save(state,counts=counts)
        if test and (any(v['maps']!=100 or v['paths']!=100 or v['returned'] for v in counts.values())):
            save(state,status='awaiting_manual_map_review',reason='Test has missing paths or returned maps;no automatic map replacement')
            print(json.dumps(state,ensure_ascii=False),flush=True);return
    assert counts['train']['paths']==10000 and counts['val']['paths']==1000
    save(state,status='verifying')
    verifier='/home/sdu/uneven_planner/src/uneven_planner/plan_manager/scripts/verify_public_20m_dataset.py'
    result=subprocess.run(['/usr/bin/python3',verifier,str(output),'--scenes','100',
        '--train-paths','100','--val-paths','10','--train-site','forest_train','--val-site','forest_val'],
        capture_output=True,text=True)
    (RUN/'dataset_verification.log').write_text(result.stdout+result.stderr)
    if result.returncode:
        save(state,status='verification_failed',returncode=result.returncode)
        raise RuntimeError('Dataset verification failed;see dataset_verification.log')
    save(state,status='completed')
    print(json.dumps(state,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
