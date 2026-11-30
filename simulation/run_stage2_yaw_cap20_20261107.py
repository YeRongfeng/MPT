"""Counterbalanced paired replay of frozen old and new best-model paths."""
import json
import subprocess
import time
from pathlib import Path

ROOT=Path('/home/sdu/MPT')
RUN=Path('/tmp/mpt_stage2_yaw_cap20_20261107')
REPORT=ROOT/'simulation/diagnostics/stage2_yaw_cap20_20261107'


def state(phase, **details):
    data=dict(phase=phase,updated_epoch=time.time(),runtime_directory=str(RUN),**details)
    for folder in [RUN,REPORT]:
        target=folder/'STATE.json';temp=target.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(target)
    print(json.dumps(data),flush=True)


def main():
    state('controller_preflight')
    subprocess.run(['/usr/bin/python3',str(RUN/'preflight.py')],check=True)
    completed=0
    for task in range(20):
        versions=['old','new'] if task%2==0 else ['new','old']
        for version in versions:
            state('executing',completed_executions=completed,total_executions=40,task_id=task,version=version)
            subprocess.run(['/usr/bin/python3',str(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py'),
                '--manifest',str(RUN/version/'manifest.json'),'--plans-dir',str(RUN/version/'plans'),
                '--executions-dir',str(RUN/version/'executions'),'--methods','path_meanflow',
                '--timeout-s','60','--reset-settle-s','8','--settle-s','8',
                '--goal-position-tolerance-m','0.35','--goal-yaw-tolerance-rad','0.35',
                '--max-consecutive-infrastructure-failures','1',
                '--task-shard-index',str(task),'--task-shard-count','20','--resume'],check=True)
            completed+=1
    state('summarizing',completed_executions=completed,total_executions=40)
    command=['/home/sdu/miniconda3/envs/vim/bin/python','-m','simulation.summarize_stage2_yaw_cap20_20261107']
    import os
    env=dict(os.environ,LD_LIBRARY_PATH='/home/sdu/miniconda3/envs/vim/lib',
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',CUDA_VISIBLE_DEVICES='',
        MPLCONFIGDIR='/tmp/mpt-cap20-summary-mpl')
    subprocess.run(command,env=env,cwd=ROOT,check=True)
    state('completed',completed_executions=completed,total_executions=40)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        state('failed',error=repr(error))
        raise
