"""Create a bounded flat fixture for two medium-distance easy-heading paths.

This is an integration fixture, not training data or vehicle calibration.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    cloud = directory/'flat.pcd'
    axis = np.arange(-9.975, 10., .05, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size, np.float32)]).astype('<f4')
    header = ('VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n')
    cloud.write_bytes(header.encode('ascii')+points.tobytes())
    zeros = np.zeros((100, 100), np.float32)
    ones = np.ones_like(zeros)
    np.savez_compressed(cloud.with_suffix('.npz'), elevation=zeros, normal_x=zeros, normal_y=zeros,
                        normal_z=ones, valid_mask=ones.astype(bool), observed_mask=ones.astype(bool),
                        resolution=.2, size=20.)
    cloud.with_suffix('.json').write_text(json.dumps({'canonical_map': True, 'domain': 'synthetic_smoke',
                                                     'site_id': 'synthetic_smoke_train', 'split': 'train'}))
    # Required split plumbing gets a distinct unused synthetic source. The
    # launch stops after train, so this is never used as evaluation evidence.
    unused = directory/'unused_synthetic_val.pcd'
    unused.write_bytes(cloud.read_bytes())
    # Only two train fixtures. No validation/final input and no original-data write.
    launch = f'''<launch>
  <include file="/home/sdu/uneven_planner/src/uneven_planner/plan_manager/launch/terrain_dataset_generation.launch">
    <arg name="generation_contract" value="scout_generation_physical_normals_points_bspline_v1"/>
    <arg name="planner_params" value="/home/sdu/uneven_planner/src/uneven_planner/plan_manager/params/scout_data_generation.yaml"/>
    <arg name="num_environments" value="1"/>
    <arg name="train_paths_per_env" value="2"/>
    <arg name="val_paths_per_env" value="0"/>
    <arg name="stop_after_train" value="true"/>
    <arg name="terminate_after_generator" value="true"/>
    <arg name="start_env_id" value="0"/>
    <arg name="dataset_dir" value="{directory}/dataset"/>
    <arg name="external_map_path" value="{cloud}"/>
    <arg name="external_map_paths" value="{cloud}"/>
    <arg name="train_external_map_paths" value="{cloud}"/>
    <arg name="val_external_map_paths" value="{unused}"/>
    <arg name="external_map_is_canonical" value="true"/>
    <arg name="canonical_primary_scene_count" value="1"/>
    <arg name="canonical_pool_start_env_id" value="0"/>
    <arg name="external_domain" value="synthetic_smoke"/>
    <arg name="train_external_site_id" value="synthetic_smoke_train"/>
    <arg name="external_map_fixed_yaw_deg" value="0"/>
    <arg name="map_pcd" value="{cloud}"/>
    <arg name="generation_random_seed" value="20261019"/>
    <arg name="medium_distance_fraction" value="1.0"/>
    <arg name="long_distance_fraction" value="0.0"/>
    <arg name="moderate_complexity_fraction" value="0.0"/>
    <arg name="high_complexity_fraction" value="0.0"/>
    <arg name="max_path_retries_before_regenerate" value="10"/>
    <arg name="mark_unplannable_canonical" value="true"/>
    <arg name="enable_rviz" value="false"/>
  </include>
</launch>'''
    (directory/'smoke.launch').write_text(launch)
    print(directory/'smoke.launch')


if __name__ == '__main__':
    main()
