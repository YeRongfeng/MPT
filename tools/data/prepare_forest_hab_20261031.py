"""Apply the requested effective ratio to the existing forest web workflow."""
import ast
import copy
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

ROOT=Path('/home/sdu/MPT')
WORKSPACE=Path('/home/sdu/uneven_planner')
SCRIPTS=WORKSPACE/'src/uneven_planner/plan_manager/scripts'
RUN=ROOT/'simulation/diagnostics/forest_hab_15_9_9p1_20261031'
OUTPUT=ROOT/'data/forest_hab_15_9_9p1_20261031'
H=.22624381082183254
PARAMS={'h':H,'min_edge':H*9/15,'max_edge':H*9.1/15}


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    generator=SCRIPTS/'terrain_dataset_generator.py';web=SCRIPTS/'serve_mother_map_review.py'
    before=generator.read_text();tree=ast.parse(before)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
    original=copy.deepcopy(function);lines=before.splitlines(keepends=True)
    changed=[]
    for node in ast.walk(function):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in PARAMS:
            name=node.targets[0].id
            assert isinstance(node.value,ast.Constant)
            old_value=node.value.value
            line=lines[node.lineno-1];prefix=line[:len(line)-len(line.lstrip())]
            lines[node.lineno-1]=f'{prefix}{name} = {PARAMS[name]!r}  # effective legacy ratio15:9:9.1;not body dimensions\n'
            changed.append(dict(name=name,before=old_value,after=PARAMS[name]))
            node.value=ast.Constant(value=PARAMS[name],kind=None)
    assert len(changed)==3
    after=''.join(lines)
    actual=next(n for n in ast.parse(after).body if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
    assert ast.dump(function,include_attributes=False)==ast.dump(actual,include_attributes=False)
    # Verify the entire module differs only by these3 literal assignments.
    expected=ast.parse(before)
    target=next(n for n in expected.body if isinstance(n,ast.FunctionDef) and n.name=='compute_map_yaw_bins')
    for node in ast.walk(target):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in PARAMS:
            node.value=ast.Constant(value=PARAMS[node.targets[0].id],kind=None)
    assert ast.dump(expected,include_attributes=False)==ast.dump(ast.parse(after),include_attributes=False)
    yaml=WORKSPACE/'src/uneven_planner/plan_manager/params/data_generation_fixed.yaml'
    for source in [generator,web,yaml]:
        dest=RUN/('before_'+source.name)
        assert not dest.exists(),'Preparation already recorded;do not overwrite source snapshots'
        shutil.copy2(source,dest)
    generator.write_text(after)
    shutil.copy2(generator,RUN/'generator_used.py')
    web_before=web.read_text()
    old='datasetDefault=`dataset/hab_only_terrain_20m/${domain}`'
    new='datasetDefault=`/home/sdu/MPT/data/${domain}_hab_15_9_9p1_20261031`'
    assert web_before.count(old)==1
    web.write_text(web_before.replace(old,new))
    manifest=WORKSPACE/'dataset/canonical/forest/reviewed_regions/approved_canonical_manifest.json'
    d=json.loads(manifest.read_text());assert len(d['train_maps'])==len(d['val_maps'])==100
    assert all(Path(p).is_file() for p in d['train_maps']+d['val_maps'])
    assert not OUTPUT.exists(),'New parameter run must not overwrite an existing dataset'
    config=dict(created_local=datetime.now().astimezone().isoformat(),
        authorization='User requested forest regeneration with the new ratio using the previous workflow',
        ratio=[15,9,9.1],parameters_m=PARAMS,changes=changed,
        canonical_manifest=str(manifest),reuse_approved_maps=True,recrop=False,
        output=str(OUTPUT),maps=dict(train=100,val=100),paths_per_map=dict(train=100,val=10),
        flow='web8767;test1 path per map;manual refill if returned;formal generation only if all200 maps pass',
        cpu_workers=4,gpu_used=False,ros_port=11412,
        planner_yaml=str(yaml),planner_search_optimizer_unchanged=True,curvature_limit=1.6,
        seed=20260815,old_dataset_untouched=str(ROOT/'data/forest'))
    (RUN/'RUN_CONFIG.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(config,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
