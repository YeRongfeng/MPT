"""Queue the approved Stage2 cap2.1 ablation after the frozen replay ends."""
import gc
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import posterior_pipeline as pipeline
from map_config import SAFETY_COST_CONFIG
from train_flow import build_parser, validate_args

ROOT = Path(__file__).resolve().parents[1]
PRIOR_RUN = ROOT/'data/path_meanflow_forest_hab_15_9_9p1_20261101'
DATASET = ROOT/'data/forest_hab_15_9_9p1_20261031'
OUTPUT = ROOT/'data/path_meanflow_forest_hab_15_9_9p1_kappa2p1_stage2_20261104'
SIMULATION = ROOT/'simulation/ros_ws/runtime/forest_hab_teb100_repeat3_20261103'


def write(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def state(phase, **details):
    record = dict(phase=phase, updated_local=datetime.now().astimezone().isoformat(), **details)
    temporary = OUTPUT/'CURRENT_STATE.tmp'
    write(temporary, record)
    temporary.replace(OUTPUT/'CURRENT_STATE.json')
    (OUTPUT/'PIPELINE_PHASE').write_text(phase+'\n')
    print(json.dumps(record), flush=True)


def arguments():
    return ['--workflow','stage2','--data_protocol','legacy',
        '--prior_checkpoint',str(OUTPUT/'frozen_stage1_prior.pth'),
        '--dataFolder',str(DATASET),'--fileDir',str(OUTPUT),
        '--num_workers','4','--seed','20260821','--mask_seed','20260821',
        '--mask_source','uav','--p_mask','0.5','--stage2_objective','direct_endpoint',
        '--stage2_use_mgda','--stage2_epochs','20','--stage2_split_seed','20260821',
        '--stage2_train_environments','100','--stage2_validation_data',str(DATASET),
        '--stage2_validation_split','val','--stage2_validation_environments','100',
        '--stage2_validation_contexts','100','--stage2_validation_sources','16',
        '--stage2_p_mask','1.0','--stage2_lr','1e-5','--stage2_batch_size','4',
        '--stage2_sources_per_context','4','--stage2_grad_clip_norm','1.0',
        '--stage2_max_updates','50000','--stage2_eval_every_updates','100',
        '--stage2_log_every_updates','100','--stage2_max_regression_rate','0.05',
        '--stage2_curvature_limit','2.1']


def prepare():
    OUTPUT.mkdir(exist_ok=False)
    args = build_parser().parse_args(arguments()); validate_args(args)
    prior = torch.load(PRIOR_RUN/'stage1_best.pth', map_location='cpu', weights_only=False)
    control = torch.load(PRIOR_RUN/'stage2_best.pth', map_location='cpu', weights_only=False)
    pipeline._require_stage2_prior_physical_config(prior, args)
    split = pipeline.stage2_environment_selection(args, prior)
    assert split == control['stage2_environment_split'], 'Environment selection differs from control'
    current = pipeline._direct_cost_config_from_args(args)
    for key,value in control['direct_cost_config'].items():
        assert current[key] == value, (key, current.get(key), value)
    expected = np.array([SAFETY_COST_CONFIG.stability_h_meters,
        SAFETY_COST_CONFIG.stability_a_meters, SAFETY_COST_CONFIG.stability_b_meters])
    cached = 0
    for folder in ['train','val']:
        for name in split['train' if folder=='train' else 'validation']:
            path = DATASET/folder/name/'stability_map.npz'
            with np.load(path) as archive:
                assert np.allclose(archive['stability_geometry_meters'],expected,rtol=0,atol=1e-12),str(path)
            cached += 1
    shutil.copy2(PRIOR_RUN/'stage1_best.pth', OUTPUT/'frozen_stage1_prior.pth')
    write(OUTPUT/'RUN_MANIFEST.json',dict(created_local=datetime.now().astimezone().isoformat(),
        authorization='User requested Stage2 training with latest h/a/b and curvature2.1',
        evidence_label='paired_stage2_curvature_threshold_ablation_validation_not_final',
        source_stage1=str(PRIOR_RUN/'stage1_best.pth'),control_stage2=str(PRIOR_RUN/'stage2_best.pth'),
        sole_training_variable='Stage2 cost/validation curvature threshold1.6->2.1',
        stage1_target_and_dataset_curvature_limit=1.6,stage2_training_curvature_limit=2.1,
        effective_safety_cost_config=pipeline._stage2_effective_safety_config(args),
        training_config=current,stability_maps_verified=cached,stability_recomputation=False,
        source_stage1_environment_split=prior['stage1_environment_split'],stage2_environment_split=split,
        same_random_seed_and_fixed_validation_conditions_as_control=True,
        command=[sys.executable,'-u','train_flow.py']+arguments(),
        protected_final_access=False,
        queue_reason='Wait for previously authorized paired simulation to finish, avoiding resource interference',
        hypothesis='Looser cap may reduce objective conflict; no guarantee of lower curvature or higher1.6 pass rate'))
    snapshot = OUTPUT/'source_snapshot'
    for name in ['posterior_pipeline.py','train_flow.py','map_config.py','grad_optimizer.py',
                 'dataLoader_dit.py','dit/Models.py','simulation/train_stage2_kappa21_20261104.py',
                 'tests/test_stage2_curvature_override.py']:
        target = snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    del prior,control
    gc.collect()
    return args


def wait_for_simulation():
    while not (SIMULATION/'completion.json').exists():
        status = json.loads((SIMULATION/'RUN_STATE.json').read_text())
        if status.get('stage') == 'failed':
            raise RuntimeError('Simulation stopped; repair its remaining replays before starting queued training')
        state('waiting_for_simulation', simulation_completed=status.get('completed'),
              simulation_total=status.get('planned_navigation_replays'))
        time.sleep(60)


def dataset(args, split, environments):
    data, _ = pipeline.make_partial_dataset(str(DATASET),split,compute_stability_map=True,
        compute_stability_if_missing=False,mask_seed=args.mask_seed,p_mask=args.stage2_p_mask,
        mask_mode='stage2_independent',mask_source=args.mask_source,
        vehicle_radius_meters=args.vehicle_radius_meters,environment_names=environments,
        dynamic_mask_noise=False,expected_environment_count=None)
    return data


def probe(args):
    state('gpu_preflight')
    model,_,_ = pipeline.load_model(args.prior_checkpoint,torch.device('cuda'))
    model.eval();model.use_gradient_checkpoint=False
    base = dataset(args,'train',['env000000'])
    epoch = pipeline.DirectCostEpochDataset(base)
    batch = next(iter(torch.utils.data.DataLoader(epoch,batch_size=4,num_workers=0)))
    generator = torch.Generator(device='cuda').manual_seed(args.seed+80000)
    strict = pipeline._direct_cost_forward(model,batch,'cuda',sources_per_context=4,
        source_generator=generator,curvature_limit=1.6)
    source = strict['source'].detach().clone()
    strict_costs = {k:strict['components'][k].detach().clone() for k in ['curvature','forbidden_region','stability']}
    del strict
    relaxed = pipeline._direct_cost_forward(model,batch,'cuda',sources_per_context=4,
        source=source,curvature_limit=2.1)
    for key in ['forbidden_region','stability']:
        assert torch.allclose(strict_costs[key],relaxed['components'][key],rtol=2e-5,atol=1e-6),key
    assert bool((relaxed['components']['curvature'] <= strict_costs['curvature']+1e-6).all())
    optimizer = pipeline._make_direct_cost_optimizer(model,args)
    optimizer.zero_grad(set_to_none=True)
    details = pipeline._direct_cost_mgda_update(model,relaxed,'cuda')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    assert torch.isfinite(norm)
    optimizer.step()
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    write(OUTPUT/'GPU_PREFLIGHT.json',dict(passed=True,contexts=4,sources_per_context=4,
        threshold_changes_only_curvature_component=True,finite_gradient_norm=float(norm),
        mgda_norm=float(details['mgda_norm']),diagnostic_updates=1,formal_updates=0,
        formal_training_reloads_untouched_frozen_stage1=True))
    del model,base,epoch,batch,relaxed,optimizer,source,strict_costs
    gc.collect();torch.cuda.empty_cache()


def assess(args):
    state('paired_validation_assessment')
    meta = torch.load(OUTPUT/'stage2_best.pth',map_location='cpu',weights_only=False)
    indices = meta['fixed_validation_indices']
    base = dataset(args,'val',meta['stage2_environment_split']['validation'])
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(base,indices),batch_size=4,
        num_workers=4,pin_memory=True)
    results = {}
    for label,path in [('control_cap1p6',PRIOR_RUN/'stage2_best.pth'),('candidate_cap2p1',OUTPUT/'stage2_best.pth')]:
        model,_,checkpoint = pipeline.load_model(path,torch.device('cuda'))
        assert list(checkpoint['fixed_validation_indices']) == list(indices)
        results[label] = pipeline.evaluate_direct_cost_stage2(model,loader,'cuda',sources_per_context=16,
            seed=args.seed+90000,curvature_limit=2.1)
        del model,checkpoint
        gc.collect();torch.cuda.empty_cache()
    write(OUTPUT/'PAIRED_COMPARISON.json',dict(complete=True,methods=results,
        common_evaluation_cost_cap=2.1,analytic_curvature_audit_points=1001,
        independent_conditions=100,sources_per_condition=16,protected_final_access=False))
    lines=['# Stage2曲率阈值对照','',
        '同Stage1、相同新h/a/b、数据、随机种子、50k更新预算；唯一训练变量为曲率阈值。',
        '同100个冻结validation条件、每条件16个source；两个模型均在同一cap2.1代价下评估，曲率另报告1.6与2.1。','',
        '| 指标 | 训练阈值1.6对照 | 训练阈值2.1候选 |','| --- | ---: | ---: |']
    for label,key in [('禁区通过率','forbidden_ok_rate'),('稳定性通过率','stability_ok_rate'),
        ('解析曲率≤1.6','analytic_curvature_ok_rate_1p6'),('解析曲率≤2.1','analytic_curvature_ok_rate_2p1'),
        ('联合通过@1.6','analytic_joint_ok_rate_1p6'),('联合通过@2.1','analytic_joint_ok_rate_2p1'),
        ('Safe@1，曲率1.6','analytic_safe_at_1_1p6'),('Safe@1，曲率2.1','analytic_safe_at_1_2p1')]:
        lines.append('| '+label+' | '+' | '.join(f'{v[key]:.2%}' for v in results.values())+' |')
    lines.append('| 同口径平均cost | '+' | '.join(f'{v["task_cost"]:.5f}' for v in results.values())+' |')
    (OUTPUT/'COMPARISON_REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    torch.set_num_threads(2)
    args = prepare()
    try:
        wait_for_simulation()
        probe(args)
        state('training_stage2',max_updates=50000,curvature_limit=2.1)
        with (OUTPUT/'stage2_training.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'train_flow.py')]+arguments(),
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assess(args)
        state('completed')
    except BaseException as error:
        state('failed',error_type=type(error).__name__,error=str(error))
        raise


if __name__ == '__main__':
    main()
