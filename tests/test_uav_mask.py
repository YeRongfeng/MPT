import numpy as np

from dataLoader_dit import (
    dense_demo_bspline,
    endpoint_yaw_corridors,
    erode_mask_for_vehicle,
    trajectory_is_allowed,
)
from uav_mask import generate_uav_observation_mask


def _route():
    x = np.linspace(-8.0, 7.0, 25, dtype=np.float32)
    return np.stack([x, 1.5 * np.sin(x / 2.5)], axis=1)


def test_uav_mask_is_deterministic_and_not_an_ellipse_cutout():
    route = _route()
    first, metadata = generate_uav_observation_mask(
        (100, 100), route, 17, return_metadata=True
    )
    second = generate_uav_observation_mask((100, 100), route, 17)
    assert np.array_equal(first, second)
    assert metadata["semantic_mode"] == "uav_observation_with_local_obstacles"
    assert 0.0 < metadata["observed_fraction"] < 1.0
    assert metadata["scan_center_count"] > metadata["corridor_anchor_count"]


def test_uav_mask_keeps_stage1_reference_route_in_vehicle_configuration_space():
    route = _route()
    mask = generate_uav_observation_mask(
        (100, 100), route, 29, require_trajectory_clear=True
    )
    vehicle_mask = erode_mask_for_vehicle(mask, vehicle_radius_meters=0.35)
    assert trajectory_is_allowed(dense_demo_bspline(route), vehicle_mask)


def test_uav_mask_zero_probability_is_complete():
    mask, metadata = generate_uav_observation_mask(
        (100, 100), _route(), 31, p_mask=0.0, return_metadata=True
    )
    assert np.all(mask == 1.0)
    assert metadata["mask_active"] is False


def test_stage2_uav_obstacles_keep_endpoint_yaw_corridors_clear_after_erosion():
    route_xy = _route()
    route_yaw = np.arctan2(
        np.gradient(route_xy[:, 1]),
        np.gradient(route_xy[:, 0]),
    ).astype(np.float32)
    route = np.column_stack([route_xy, route_yaw])
    start_corridor, goal_corridor = endpoint_yaw_corridors(route)

    for seed in range(128):
        mask = generate_uav_observation_mask(
            (100, 100),
            route,
            seed,
            require_trajectory_clear=False,
        )
        vehicle_mask = erode_mask_for_vehicle(
            mask,
            vehicle_radius_meters=0.35,
        )
        assert trajectory_is_allowed(start_corridor, vehicle_mask), seed
        assert trajectory_is_allowed(goal_corridor, vehicle_mask), seed


def test_v1_matches_pre_gate1_pixel_fixtures():
    from pathlib import Path
    from uav_mask import generate_uav_observation_layers

    with np.load(Path(__file__).parent / "fixtures/uav_v1_gate1_pixels.npz") as fixture:
        for seed, probability, clear in [(17, 1., True), (29, 1., True), (31, 0., True),
                                          (41, .5, True), (2, 1., False), (127, 1., False)]:
            for profile in ({}, {"obstacle_profile": "v1"}):
                observed, obstacle, _ = generate_uav_observation_layers(
                    (100, 100), fixture["path"], seed, p_mask=probability,
                    require_trajectory_clear=clear, **profile,
                )
                np.testing.assert_array_equal(observed, fixture[f"observed_{seed}"])
                np.testing.assert_array_equal(obstacle, fixture[f"obstacle_{seed}"])


def test_v1_metadata_measures_final_obstacles_and_eroded_connectivity():
    from scipy.ndimage import label
    from uav_mask import generate_uav_observation_layers

    path = _route()
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.], np.cumsum(lengths)])
    distances = np.linspace(0., cumulative[-1], max(200, len(path) * 8))
    dense = np.stack([np.interp(distances, cumulative, path[:, axis]) for axis in range(2)], axis=1)
    pixels = np.floor((dense + 10.) / .2).astype(int)
    saw_blocked_path = False
    for seed in (2, 4, 17, 127):
        observed, obstacle, metadata = generate_uav_observation_layers(
            (100, 100), path, seed, require_trajectory_clear=False,
        )
        blocked = obstacle[pixels[:, 1], pixels[:, 0]]
        runs = np.flatnonzero(np.diff(np.pad(blocked.astype(int), (1, 1))))
        longest = max(runs[1::2] - runs[::2], default=0)
        assert metadata["demo_blocked_fraction"] == float(blocked.mean())
        saw_blocked_path |= bool(blocked.any())
        assert metadata["demo_max_contiguous_blocked_fraction"] == longest / len(blocked)
        configuration = erode_mask_for_vehicle(observed & ~obstacle, vehicle_radius_meters=.35)
        components, _ = label(configuration, structure=np.ones((3, 3)))
        ids = components[pixels[[0, -1], 1], pixels[[0, -1], 0]]
        connected = bool(ids[0] and ids[0] == ids[1])
        assert metadata["raw_connectivity_counts"] == {"connected": int(connected), "disconnected": int(not connected)}
    assert saw_blocked_path


FOREST_BOUNDS = (-12., 12., -12., 12.)


def _forest_route():
    route_xy = _route()
    yaw = np.arctan2(np.gradient(route_xy[:, 1]), np.gradient(route_xy[:, 0]))
    poses = np.column_stack([route_xy, yaw])
    dense = dense_demo_bspline(poses)
    mask_path = np.column_stack([dense, np.zeros(len(dense))])
    mask_path[[0, -1], 2] = poses[[0, -1], 2]
    return poses, dense, mask_path


def _forest_layers(path, seed, **kwargs):
    from uav_mask import generate_uav_observation_layers

    return generate_uav_observation_layers(
        (120, 120), path, seed, bounds=FOREST_BOUNDS, obstacle_profile="forest_v2", **kwargs,
    )


def _assert_endpoint_corridors(poses, configuration):
    for corridor in endpoint_yaw_corridors(poses):
        assert trajectory_is_allowed(corridor, configuration, bounds=FOREST_BOUNDS)


def _assert_layer_statistics(observed, obstacle, metadata, path, radius):
    from scipy.ndimage import label
    from uav_mask import _resample_path

    # Independent queries of the returned pixels, including the longest run.
    dense = _resample_path(path[:, :2], .05)
    pixels = np.floor((dense + 12.) / .2).astype(int)
    blocked = obstacle[pixels[:, 1], pixels[:, 0]]
    longest = run = 0
    for value in blocked:
        run = run + 1 if value else 0
        longest = max(longest, run)
    assert metadata["demo_blocked_fraction"] == float(blocked.mean())
    assert metadata["demo_max_contiguous_blocked_fraction"] == longest / len(blocked)
    configuration = erode_mask_for_vehicle(observed & ~obstacle, vehicle_radius_meters=radius)
    components, _ = label(configuration, structure=np.ones((3, 3), dtype=int))
    ids = components[pixels[[0, -1], 1], pixels[[0, -1], 0]]
    connected = bool(ids[0] and ids[0] == ids[1])
    assert metadata["config_space_connected"] == connected
    assert metadata["raw_connectivity_counts"] == {"connected": int(connected), "disconnected": int(not connected)}
    assert metadata["obstacle_fraction"] == float(obstacle.mean())
    assert metadata["observed_fraction"] == float(observed.mean())
    assert metadata["masked_fraction"] == float(1. - (observed & ~obstacle).mean())
    return configuration


def test_forest_stage1_100_seeds_both_vehicle_radii_and_complete_obstacles():
    poses, dense, path = _forest_route()
    for radius in (.2, .35):
        complete_count = complete_with_obstacles = 0
        for seed in range(100):
            observed, obstacle, metadata = _forest_layers(path, seed, p_mask=.5, vehicle_radius_m=radius)
            configuration = _assert_layer_statistics(observed, obstacle, metadata, path, radius)
            assert trajectory_is_allowed(dense, configuration, bounds=FOREST_BOUNDS), (radius, seed)
            _assert_endpoint_corridors(poses, configuration)
            assert metadata["demo_blocked_fraction"] == 0.
            if metadata["placed_obstacle_count"]:
                assert .40 <= metadata["near_route_obstacle_count"] / metadata["placed_obstacle_count"] <= .50
            if observed.all():
                complete_count += 1
                complete_with_obstacles += int(obstacle.any())
        assert complete_count >= 35
        assert .70 <= complete_with_obstacles / complete_count <= .98


def test_forest_stage2_100_seeds_connected_and_truthful_blockage():
    poses, _, path = _forest_route()
    blocked_count = 0
    for seed in range(100):
        observed, obstacle, metadata = _forest_layers(
            path, seed, require_trajectory_clear=False, vehicle_radius_m=.35,
        )
        configuration = _assert_layer_statistics(observed, obstacle, metadata, path, .35)
        assert metadata["config_space_connected"], seed
        _assert_endpoint_corridors(poses, configuration)
        blocked_count += metadata["demo_blocked_fraction"] > 0
    assert 40 <= blocked_count <= 75


def test_forest_rejects_disconnecting_obstacles_in_narrow_corridor():
    # A deliberately narrow supported-use scan corridor makes rollback reachable.
    path = np.array([[-8., 0., 0.], [8., 0., 0.]])
    rejected = 0
    for seed in range(12):
        _, _, metadata = _forest_layers(
            path, seed, require_trajectory_clear=False, vehicle_radius_m=.35,
            scan_radius_m=.5, random_scan_count=2,
        )
        assert metadata["config_space_connected"]
        rejected += metadata["connectivity_rejected_obstacle_count"]
    assert rejected > 0


def test_forest_determinism_zero_probability_and_profile_validation():
    import pytest
    from uav_mask import generate_uav_observation_layers

    _, _, path = _forest_route()
    first = _forest_layers(path, 19)
    second = _forest_layers(path, 19)
    for left, right in zip(first[:2], second[:2]):
        np.testing.assert_array_equal(left, right)
    assert first[2] == second[2]
    observed, obstacle, metadata = _forest_layers(path, 19, p_mask=0.)
    assert observed.all() and not obstacle.any() and not metadata["mask_active"]
    assert metadata["semantic_mode"] == "complete"
    assert metadata["mask_generation_semantics"] == "uav_footprint_observation_forest_obstacles_v2"
    observed, obstacle, _ = _forest_layers(path, 19, p_mask=0., complete_obs_obstacle_prob=1.)
    assert observed.all() and obstacle.any()
    with pytest.raises(ValueError, match="obstacle_profile"):
        generate_uav_observation_layers((120, 120), path, 19, obstacle_profile="unknown")


def test_forest_generation_mean_under_15ms():
    from time import perf_counter

    _, _, path = _forest_route()
    _forest_layers(path, 0)
    for clear in (True, False):
        started = perf_counter()
        for seed in range(60):
            _forest_layers(path, seed, require_trajectory_clear=clear, vehicle_radius_m=.2)
        assert (perf_counter() - started) / 60 <= .015


def test_forest_cli_dataset_dispatch_and_metadata_versions():
    import pytest
    from dataLoader_dit import UnevenPathDataLoader, FOREST_MASK_GENERATION_SEMANTICS
    from posterior_pipeline import _mask_distribution, _mask_generation_semantics, _require_stage2_mask_generation_semantics
    from train_flow import build_parser

    assert build_parser().parse_args([]).mask_source == "uav"
    args = build_parser().parse_args(["--mask_source", "uav_forest"])
    dataset = UnevenPathDataLoader([], "/unused", mask_source=args.mask_source)
    _, _, path = _forest_route()
    _, metadata = dataset._make_partial_mask(0, (120, 120), path, bounds=FOREST_BOUNDS, return_metadata=True)
    assert metadata["mask_generation_semantics"] == FOREST_MASK_GENERATION_SEMANTICS
    for stage2 in (False, True):
        assert len({_mask_generation_semantics(source, stage2=stage2) for source in ("uav", "uav_forest", "legacy")}) == 3
        assert len({_mask_distribution(source, stage2=stage2) for source in ("uav", "uav_forest", "legacy")}) == 3
    checkpoint = {"mask_source": "uav_forest", "mask_generation_semantics": FOREST_MASK_GENERATION_SEMANTICS}
    _require_stage2_mask_generation_semantics(checkpoint, "uav_forest")
    with pytest.raises(ValueError, match="semantics"):
        _require_stage2_mask_generation_semantics(checkpoint, "uav")


def test_forest_checkpoint_loads_in_stage2_deployment_export_and_baseline(tmp_path):
    import torch
    from baselines.path_meanflow import load_path_meanflow
    from deployment.export_bundle import export
    from deployment.inference import load_inference_model
    from posterior_pipeline import load_model, default_model_args, REPRESENTATION_SEMANTIC_VERSION
    from dit.Models import PathMeanFlowTransformer

    model_args = dict(default_model_args(), n_layers=1, n_heads=2, d_model=32, d_inner=64)
    model = PathMeanFlowTransformer(**model_args)
    checkpoint = dict(model_state_dict=model.state_dict(), model_args=model_args,
                      representation_semantic_version=REPRESENTATION_SEMANTIC_VERSION,
                      mask_source="uav_forest", stage="stage1",
                      mask_generation_semantics="uav_footprint_observation_forest_obstacles_v2")
    saved = tmp_path / "forest_stage1.pth"
    torch.save(checkpoint, saved)
    assert load_model(saved, torch.device("cpu"))[2]["mask_source"] == "uav_forest"
    assert load_inference_model(saved, torch.device("cpu"))[1]["mask_source"] == "uav_forest"
    assert load_path_meanflow(str(saved), device="cpu")[1]["mask_source"] == "uav_forest"
    bundle = tmp_path / "bundle"
    export(saved, bundle)
    exported = load_inference_model(bundle / "models/path_meanflow.pth", torch.device("cpu"))[1]
    assert exported["mask_source"] == "uav_forest"
    assert exported["mask_generation_semantics"] == checkpoint["mask_generation_semantics"]
