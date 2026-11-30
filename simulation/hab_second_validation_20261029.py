"""Unseen plane angles/headings/speed as a second frozen-candidate check."""
import argparse
import json
import shutil

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,write,plane_accept

SECOND=RUN/'second_plane_validation'


def prepare():
    assert (RUN/'frozen_candidate.json').exists()
    SECOND.mkdir(exist_ok=False)
    frozen=json.loads((RUN/'frozen_candidate.json').read_text())
    scope=dict(frozen['scope']);scope.update(
        evidence_label='secondary_heldout_plane_validation_not_final',
        commands={'hold':[0.,0.],'straight06':[.6,0.],'left06':[.6,.05],'right06':[.6,-.05]},
        plane_angles_deg=[30.,36.,42.],plane_headings_deg=[15.,60.,195.,240.],
        fit_rule='No fitting permitted. Same15:8.5:10 candidate frozen by the original development data.',
        secondary_gate='Both real-map and unseen-plane domains must not regress; at least one domain must strictly improve. See MULTIDOMAIN_ADMISSION_RULE.json frozen before discriminating outcomes.',
        validation_candidate=frozen['candidate']['parameters'],new_speed_response_role='Flat references only, never tune candidate using them')
    cases=[dict(stage='flat_reference',angle_deg=0.,heading_plane_deg=0.,mode=mode,repeat=i)
           for mode in scope['commands'] for i in range(3)]
    cases += [dict(stage='validation',angle_deg=angle,heading_plane_deg=heading,mode=mode,repeat=0)
              for angle in scope['plane_angles_deg'] for heading in scope['plane_headings_deg'] for mode in scope['commands']]
    write(SECOND/'plane_plan.json',dict(scope=scope,cases=cases))
    write(SECOND/'scope.json',scope)
    shutil.copy2(RUN/'source_robot.urdf',SECOND/'source_robot.urdf')
    source=(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/calibrate_hab_operational_20261029.py').read_text()
    source=source.replace('sys.path.insert(0,str(Path(__file__).resolve().parents[5]))',
        'sys.path.insert(0,'+repr(str(ROOT))+')')
    source=source.replace('from simulation.hab_operational_calibration_20261029 import RUN, write',
        'from simulation.hab_operational_calibration_20261029 import RUN as BASE_RUN, write\nRUN=BASE_RUN/"second_plane_validation"')
    source=source.replace("if case['stage']=='development':","if case['stage']=='validation':")
    (SECOND/'measure.py').write_text(source)
    write(SECOND/'frozen_parameters.json',dict(original=frozen['original'],candidate=frozen['candidate']['parameters'],
        frozen_before_all_secondary_measurements=True,no_refitting=True))
    print(json.dumps(dict(flat_references=12,unseen_validation_cases=48,total=60),indent=2))


def freeze_predictions():
    assert not (SECOND/'frozen_predictions.json').exists()
    payload=json.loads((SECOND/'plane_trials.json').read_text())
    assert len(payload['trials'])==12 and all(row['stage']=='flat_reference' for row in payload['trials'])
    frozen=json.loads((SECOND/'frozen_parameters.json').read_text());plan=json.loads((SECOND/'plane_plan.json').read_text())
    prediction={}
    for label,parameters in frozen.items():
        if label not in ['original','candidate']:continue
        prediction[label]=dict(parameters=parameters,rows=[dict(trial_id=index,
            accepted=plane_accept(case,parameters,payload['flat_references']))
            for index,case in enumerate(plan['cases']) if case['stage']=='validation'])
    write(SECOND/'frozen_predictions.json',dict(frozen_before_validation_measurements=True,
        references_role='New0.6m/s flat instrument response only; no candidate tuning',predictions=prediction))
    print(json.dumps({label:sum(row['accepted'] for row in value['rows']) for label,value in prediction.items()},indent=2))


def summarize():
    payload=json.loads((SECOND/'plane_trials.json').read_text());assert payload['complete']
    rows=[r for r in payload['trials'] if r['stage']=='validation'];assert len(rows)==48
    predictions=json.loads((SECOND/'frozen_predictions.json').read_text())['predictions'];observed={r['trial_id']:r['passed'] for r in rows}
    metrics={}
    for label,p in predictions.items():
        metrics[label]=dict(parameters=p['parameters'],trials=48,observed_pass=sum(observed.values()),
            accepted=sum(row['accepted'] for row in p['rows']),
            accepted_observed_pass=sum(row['accepted'] and observed[row['trial_id']] for row in p['rows']),
            accepted_observed_fail=sum(row['accepted'] and not observed[row['trial_id']] for row in p['rows']))
    old,new=metrics['original'],metrics['candidate']
    nonregression=new['accepted_observed_pass']>=old['accepted_observed_pass'] and new['accepted_observed_fail']<=old['accepted_observed_fail']
    result=dict(complete=True,candidate_unchanged=True,metrics=metrics,secondary_nonregression=nonregression,
        secondary_strict_improvement=nonregression and (new['accepted_observed_pass']>old['accepted_observed_pass'] or new['accepted_observed_fail']<old['accepted_observed_fail']),
        production_modified=False,parameters_refitted=False,
        evidence_label='secondary_heldout_plane_calibration_not_final')
    write(SECOND/'result.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','freeze','summarize']);args=parser.parse_args()
    {'prepare':prepare,'freeze':freeze_predictions,'summarize':summarize}[args.action]()
