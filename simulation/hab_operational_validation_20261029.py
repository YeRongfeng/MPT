"""Prepare the frozen candidate's independent real-map screening validation."""
import argparse
import ast
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates

from simulation.hab_operational_calibration_20261029 import ROOT,RUN,write


def prepare():
    import torch
    frozen=json.loads((RUN/'frozen_candidate.json').read_text())
    assert frozen['development_strict_Pareto_improvement'], 'No development improvement; keep validation unexecuted'
    val=RUN/'validation';assert not (val/'executions').exists()
    grid=np.load(ROOT/'simulation/ros_ws/runtime/map_my_full_grid.npz')
    predicate=(RUN/'frozen_legacy_predicate.py').read_text()
    source=(ROOT/'dataLoader_dit.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='generate_sdf_from_yaw_stability')
    sdf_code=ast.get_source_segment(source,node);(RUN/'frozen_esdf.py').write_text(sdf_code+'\n')
    manifest=json.loads((val/'manifest.json').read_text());predictions={}
    for label,parameters in [('original',frozen['original']),('candidate',frozen['candidate']['parameters'])]:
        h,a,b=parameters
        namespace={'torch':torch,'np':np,'math':math,'SAFETY_COST_CONFIG':SimpleNamespace(
            stability_h_meters=h,stability_a_meters=a,stability_b_meters=b)}
        exec(predicate,namespace);exec(sdf_code,namespace)
        yaw_map=namespace['compute_map_yaw_bins'](*(torch.tensor(grid[k],dtype=torch.float32)
            for k in ['normal_x','normal_y','normal_z']),yaw_bins=36)
        esdf=namespace['generate_sdf_from_yaw_stability'](yaw_map,voxel_size_xy=float(grid['x'][1]-grid['x'][0]),yaw_weight=1.4).numpy()
        wrapped=np.concatenate([esdf[:,:,-1:],esdf,esdf[:,:,:1]],axis=2)
        rows=[]
        for task in manifest['tasks']:
            plan=json.loads((val/'plans/calibration_reference'/f'task_{task["task_id"]:03d}.json').read_text())
            path=np.array(plan['path']);coords=np.array([(path[:,1]-grid['y'][0])/(grid['y'][1]-grid['y'][0]),
                (path[:,0]-grid['x'][0])/(grid['x'][1]-grid['x'][0]),
                ((path[:,2]+np.pi)%(2*np.pi))*36/(2*np.pi)+1])
            margin=map_coordinates(wrapped,coords,order=1,mode='nearest')
            rows.append(dict(task_id=task['task_id'],minimum_legacy_esdf_m=float(margin.min()),accepted=bool(margin.min()>=.15)))
        predictions[label]=dict(parameters=parameters,rows=rows,accepted=sum(r['accepted'] for r in rows))
    write(val/'frozen_predictions.json',dict(evidence_label='calibration_heldout_diagnostic_not_final',
        frozen_before_execution=True,criterion='same original36-bin XY-yaw ESDF with margin>=0.15m on all200 reference points',predictions=predictions))
    old=ROOT/'simulation/ros_ws/runtime/upstream_teb20_20261029'
    shutil.copytree(old/'native_config',val/'native_config')
    import yaml
    p=val/'native_config/teb_local_planner_params.yaml';config=yaml.safe_load(p.read_text())
    config['TebLocalPlannerROS']['global_plan_viapoint_sep']=.2;p.write_text(yaml.safe_dump(config,sort_keys=False))
    launch=(old/'simulation.launch').read_text().replace(str(old/'native_config'),str(val/'native_config'))
    (val/'simulation.launch').write_text(launch)
    runner=(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_preliminary_batch.py').read_text()
    start=runner.index('METHODS = (');end=runner.index('\nEVIDENCE_LABEL',start)
    (val/'run_batch.py').write_text(runner[:start]+'METHODS = ("calibration_reference",)\n'+runner[end:])
    smoke=(ROOT/'simulation/ros_ws/src/mpt_simulation_bridge/scripts/run_path_smoke.py').read_text()
    old='''        if join_error > float(args.max_start_error_m):
            raise ValueError(f"path starts {join_error:.3f} m from the current robot pose")'''
    new='''        start_up_z = math.cos(start_sample["roll"])*math.cos(start_sample["pitch"])
        if join_error > float(args.max_start_error_m) or start_up_z < math.cos(math.radians(60.0)):
            _write_json(args.output, {
                "evidence_label": "calibration_heldout_diagnostic_not_final",
                "status": "failed", "move_base_succeeded": False, "timed_out": False,
                "failure_reason": "unsafe_start_after_settle", "start": start_sample,
                "final": start_sample, "samples": [start_sample],
                "requested_start_error_m": join_error, "tracking_max_error_m": join_error,
                "goal_position_tolerance_m": float(args.goal_position_tolerance_m),
                "goal_yaw_tolerance_rad": float(args.goal_yaw_tolerance_rad),
                "orientation_mode": args.orientation_mode,
                "move_base_restarted_before_task": bool(args.restart_move_base),
                "path_json": args.path_json,
            })
            return 2'''
    assert old in smoke
    (val/'run_path_calibration.py').write_text(smoke.replace(old,new,1))
    runner=(val/'run_batch.py').read_text()
    old_command='''                "rosrun",
                "mpt_simulation_bridge",
                "run_path_smoke.py",'''
    assert old_command in runner
    runner=runner.replace(old_command,'                "/usr/bin/python3",\n                '+repr(str(val/'run_path_calibration.py'))+',',1)
    (val/'run_batch.py').write_text(runner)
    write(val/'run_manifest.json',dict(scope=frozen['scope'],candidate=frozen['candidate'],
        controller_change_from_prior_diagnostic='via-point spacing0.2m enabled for all calibration routes so the measured vehicle follows the path whose support is being classified',
        paths_frozen_before_fit=True,predictions_frozen_before_execution=True,model_training=False,protected_final_access=False))
    print(json.dumps({label:dict(parameters=p['parameters'],accepted=p['accepted']) for label,p in predictions.items()},indent=2))


def summarize():
    val=RUN/'validation';frozen=json.loads((RUN/'frozen_candidate.json').read_text());contract=frozen['scope']
    predictions=json.loads((val/'frozen_predictions.json').read_text())['predictions']
    manifest=json.loads((val/'manifest.json').read_text());observations=[]
    for task in manifest['tasks']:
        row=json.loads((val/'executions/calibration_reference'/f'task_{task["task_id"]:03d}.json').read_text())
        assert row['status']!='infrastructure_failure'
        up=np.cos([s['roll'] for s in row['samples']])*np.cos([s['pitch'] for s in row['samples']])
        maximum_tilt=float(np.degrees(np.arccos(np.clip(up,-1,1))).max())
        reasons=[]
        if row['status']!='succeeded':reasons.append('navigation_not_completed')
        if maximum_tilt>contract['validation_max_body_tilt_deg']:reasons.append('excessive_body_tilt')
        if row['tracking_max_error_m']>contract['validation_max_tracking_error_m']:reasons.append('left_reference_corridor')
        if abs(row['final']['linear_x'])>contract['validation_terminal_abs_linear_mps'] or abs(row['final']['angular_z'])>contract['validation_terminal_abs_yaw_rate_rps']:reasons.append('not_low_speed_at_end')
        observations.append(dict(task_id=task['task_id'],passed=not reasons,failure_reasons=reasons,
            maximum_tilt_deg=maximum_tilt,navigation_status=row['status'],tracking_max_error_m=row['tracking_max_error_m']))
    metrics={}
    for label,prediction in predictions.items():
        accepted=np.array([r['accepted'] for r in prediction['rows']]);passed=np.array([r['passed'] for r in observations])
        metrics[label]=dict(parameters=prediction['parameters'],trials=len(passed),observed_pass=int(passed.sum()),
            accepted=int(accepted.sum()),accepted_observed_pass=int((accepted&passed).sum()),
            accepted_observed_fail=int((accepted&~passed).sum()),rejected_observed_pass=int((~accepted&passed).sum()))
    old,new=metrics['original'],metrics['candidate']
    admitted=(new['accepted_observed_fail']<=old['accepted_observed_fail'] and new['accepted_observed_pass']>=old['accepted_observed_pass']
        and (new['accepted_observed_fail']<old['accepted_observed_fail'] or new['accepted_observed_pass']>old['accepted_observed_pass']))
    result=dict(evidence_label='operational_parameter_heldout_calibration_diagnostic_not_final',complete=True,
        independent_validation_admitted=admitted,metrics=metrics,observations=observations,
        route_count=len(observations),validation_addendum=(json.loads((val/'BOUNDARY_ADDENDUM.json').read_text())
            if (val/'BOUNDARY_ADDENDUM.json').exists() else None),
        production_parameters_modified=False,training_started=False,
        limits='Base40 plus outcome-blind boundary routes; predeclared operating criteria, not a natural-map safety rate or proof of improved neural-planner training')
    write(RUN/'validation_result.json',result)
    lines=['# 有效h/a/b标定：旧15:8:15与冻结候选','',
        '先在实际速度/左右转向的受控坡面拟合；基础40条新真实地图路线在拟合前冻结。两组在基础40条上的放行预测完全相同，因此执行前追加了两边各2条分歧路线，共44条，候选和阈值不改。',
        '两套筛查预测共享同一次路线实际执行，避免把重复仿真波动混入参数优劣。','',
        '| 指标 | 原15:8:15 | 冻结候选 |','| --- | ---: | ---: |',
        '| 参数（有效旧接口比例） | '+' | '.join(str(metrics[x]['parameters']) for x in ['original','candidate'])+' |']
    for label,key in [('实际运行通过','observed_pass'),('判为可通行','accepted'),('放行且实际通过','accepted_observed_pass'),
                      ('误放行：实际未通过','accepted_observed_fail'),('保守拒绝：实际通过','rejected_observed_pass')]:
        lines.append('| '+label+' | '+' | '.join(str(metrics[x][key]) for x in ['original','candidate'])+' |')
    lines+=['',f'独立验证是否严格优于原参数：{admitted}。',
        '判定要求误放行不增加、保留通过工况不减少，至少一项严格改善。失败不改阈值，不用本轮验证结果重拟合。',
        '边界路线是按冻结预测差异选取的定向诊断，不按实际结果筛选，也不把整体通过率当成自然地图成功率。',
        '有效参数不是车体真实尺寸；真实几何、车辆物理模型均保持不变。',
        '运行通过要求导航成功且满足0.35m/0.35rad、终点低速、车身倾角不超过60°、参考路径最大偏差不超过0.5m。',
        '仅为当前场景与操作准则的筛查标定，不等于碰撞安全证明，不保证神经网络训练一定提升。未修改生产参数或启动重训。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','summarize']);args=parser.parse_args()
    prepare() if args.action=='prepare' else summarize()
