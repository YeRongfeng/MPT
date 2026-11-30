"""Recompute all actual Stage2 fields from frozen launch formulas; read only."""
import ast
import json
import math
from pathlib import Path

import numpy as np
import torch

import dataLoader_dit as dl
from map_config import MAP_CONFIG, SAFETY_COST_CONFIG, STABILITY_MAP_FILENAME

ROOT = Path('/home/sdu/MPT')
RUN = ROOT/'data/path_meanflow_forest_hab_15_9_9p1_yaw_v5_stage2_20261106'
DATA = ROOT/'data/forest_hab_15_9_9p1_yaw_v5_20261104'
OUT = ROOT/'simulation/diagnostics/stage2_yaw_provenance_20261107'


def extract(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(torch=torch, np=np, math=math, SAFETY_COST_CONFIG=SAFETY_COST_CONFIG)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    OUT.mkdir(exist_ok=False)
    source_equal = {name: (RUN/'source_snapshot'/name).read_bytes() == (ROOT/name).read_bytes()
                    for name in ['posterior_pipeline.py', 'dataLoader_dit.py', 'map_config.py',
                                 'grad_optimizer.py', 'train_flow.py', 'dit/Models.py']}
    assert all(source_equal.values()), source_equal
    frozen = RUN/'source_snapshot/dataLoader_dit.py'
    new_formula = extract(frozen, 'compute_map_yaw_bins')
    sdf_formula = extract(frozen, 'generate_sdf_from_yaw_stability')
    old_formula = extract(ROOT/'data/path_meanflow_forest_hab_15_9_9p1_20261101/source_snapshot/dataLoader_dit.py',
                          'compute_map_yaw_bins')
    rows = []
    for split in ['train', 'val']:
        names = sorted(p.name for p in (DATA/split).glob('env*') if p.is_dir())
        loader = dl.UnevenPathDataLoader(names, str(DATA/split), compute_stability_map=True,
            use_precomputed_stability=True, compute_stability_if_missing=False,
            encode_path_coordinates=False, partial_observation=False, include_mask=False)
        for name in names:
            static = loader._get_env_static_data(name)
            normals = [static[k] for k in ['normal_x', 'normal_y', 'normal_z']]
            fresh = new_formula(*normals, yaw_bins=36).cpu().numpy()
            legacy = old_formula(*normals, yaw_bins=36).cpu().numpy()
            cost = np.asarray(sdf_formula(fresh, voxel_size_xy=MAP_CONFIG.resolution,
                                        yaw_weight=SAFETY_COST_CONFIG.yaw_esdf_weight))
            path = DATA/split/name/STABILITY_MAP_FILENAME
            with np.load(path) as cached:
                assert str(cached['semantic_version'].item()) == dl.STABILITY_MAP_SEMANTIC_VERSION
                assert np.array_equal(cached['yaw_stability'], fresh), (split, name, 'labels')
                assert np.array_equal(cached['cost_map'], cost), (split, name, 'cost')
                assert np.array_equal(static['cost_map'], cost), (split, name, 'actual loader')
                rows.append(dict(split=split, environment=name,
                    old_new_changed_bins=int(np.count_nonzero(fresh != legacy)),
                    new_formula_cache_equal=True, new_sdf_cache_equal=True,
                    actual_loader_equal=True, bytes=path.stat().st_size,
                    cache_mtime=path.stat().st_mtime))
            loader.env_static_cache.clear()
        print(split, 'all verified', len(names), flush=True)
    checkpoint = torch.load(RUN/'stage2_best.pth', map_location='cpu', weights_only=False)
    provenance = {k: checkpoint.get(k) for k in ['source_checkpoint','stage2_validation_data',
        'stage2_validation_split','privileged_cost_semantics','stage2_use_mgda','stage2_optimizer',
        'stage2_global_update','safety_cost_config']}
    assert provenance['privileged_cost_semantics'].endswith('_v14')
    assert Path(provenance['stage2_validation_data']) == DATA
    assert provenance['stage2_use_mgda'] is True and provenance['stage2_optimizer'] == 'SGD'
    result = dict(status='passed',source_snapshot_matches_current=source_equal,
        cache_filename=STABILITY_MAP_FILENAME,semantic_version=dl.STABILITY_MAP_SEMANTIC_VERSION,
        train_verified=sum(r['split']=='train' for r in rows),
        val_verified=sum(r['split']=='val' for r in rows),
        changed_maps_against_old_formula=sum(r['old_new_changed_bins']>0 for r in rows),
        changed_bins_against_old_formula=sum(r['old_new_changed_bins'] for r in rows),
        checkpoint=provenance,files_modified=False,training_started=False,gpu_used=False,rows=rows)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)


if __name__ == '__main__':
    main()
