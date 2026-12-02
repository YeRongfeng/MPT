"""Map-frame registration, UAV point cropping, segmentation and planner inputs."""

from dataclasses import dataclass
import json
from functools import cached_property
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .obstacle_spawner import footprint, synthesize_obstacle_pointcloud


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    elevation: np.ndarray
    normals: np.ndarray
    resolution: float

    @cached_property
    def centers(self):
        return np.stack(np.meshgrid(self.x, self.y), axis=-1)

    @property
    def bounds(self):
        half = self.resolution / 2
        return self.x[0]-half, self.x[-1]+half, self.y[0]-half, self.y[-1]+half

    @cached_property
    def height_interpolator(self):
        return RegularGridInterpolator((self.y, self.x), self.elevation, bounds_error=True)

    def height_at(self, x, y):
        return self.height_interpolator((y, x))

    def indices(self, xy):
        xmin, _, ymin, _ = self.bounds
        col, row = np.floor((np.asarray(xy) - [xmin, ymin])/self.resolution).astype(int).T
        return row, col

    def contains_indices(self, row, col):
        return (row >= 0) & (col >= 0) & (row < len(self.y)) & (col < len(self.x))


def load_grid(path):
    with np.load(path) as data:
        meta = json.loads(data["metadata_json"].item())
        normals = np.stack([data[f"normal_{axis}"] for axis in "xyz"], axis=-1)
        grid = Grid(data["x"], data["y"], data["elevation"], normals, meta["resolution"])
    if meta["frame_id"] != "map":
        raise ValueError("The elevation grid must be in the map frame")
    return grid


def crop_grid(full, bounds=(-10, 10, -10, 10), resolution=0.2):
    xmin, xmax, ymin, ymax = bounds
    x = xmin + (np.arange(round((xmax-xmin)/resolution)) + .5)*resolution
    y = ymin + (np.arange(round((ymax-ymin)/resolution)) + .5)*resolution
    xx, yy = np.meshgrid(x, y)
    normals = RegularGridInterpolator((full.y, full.x), full.normals)((yy, xx))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return Grid(x, y, full.height_at(xx, yy), normals, resolution)


def read_pcd(path):
    import open3d

    points = np.asarray(open3d.io.read_point_cloud(str(path)).points)
    if len(points) == 0:
        raise ValueError(f"No points in {path}")
    return points[np.isfinite(points).all(axis=1)]


def audit_registration(points, full, world_path, mesh_path):
    """Compare sampled PCD and NPZ heights against transformed DAE vertices."""
    world = ET.parse(world_path).getroot().find("world")
    model = world.find("model[@name='map_my']")
    link = model.find("link")
    geometry = link.find("collision/geometry/mesh")
    model_pose = np.fromstring(model.findtext("pose", "0 0 0 0 0 0"), sep=" ")
    link_pose = np.fromstring(link.findtext("pose"), sep=" ")
    state_pose = np.fromstring(world.findtext("state/model[@name='map_my']/pose"), sep=" ")
    scale = np.fromstring(geometry.findtext("scale"), sep=" ")
    if (np.any([model_pose, link_pose, state_pose]) or not np.all(scale == 1)
            or geometry.findtext("uri") != "model://map_my/meshes/map_my.dae"
            or world.find("physics").attrib["type"] != "ode"):
        raise ValueError("Unexpected map_my collision transform or physics")
    # The supplied Collada has a single terrain geometry and large texture arrays.
    with open(mesh_path, "rb") as mesh:
        for line in mesh:
            if b'id="pPlane1-mesh-positions-array"' in line:
                vertices = np.fromstring(line.split(b">", 1)[1].split(b"<", 1)[0],
                                         sep=" ").reshape(-1, 3)
            if b'<matrix sid="transform">' in line:
                matrix = np.fromstring(line.split(b">", 1)[1].split(b"<", 1)[0],
                                       sep=" ").reshape(4, 4)
                break
    vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    tree = cKDTree(vertices[:, :2])
    report = {"world_model_pose": model_pose.tolist(), "world_link_pose": link_pose.tolist(),
              "world_state_pose": state_pose.tolist(), "world_mesh_scale": scale.tolist(),
              "dae_transform": matrix.tolist(), "pcd_to_world_translation": [0, 0, 0],
              "pcd_to_world_scale": [1, 1, 1], "mesh_bounds": [vertices.min(0).tolist(), vertices.max(0).tolist()],
              "mesh_vertices": len(vertices)}
    for name, xyz in (("pcd", points),
                      ("npz", np.column_stack([full.centers.reshape(-1, 2), full.elevation.ravel()]))):
        core = xyz[(np.abs(xyz[:, :2]) < 10).all(1) & np.isfinite(xyz).all(1)]
        distance, indices = tree.query(core[:, :2])
        residual = core[:, 2] - vertices[indices, 2]
        residuals = np.quantile(residual, [.01, .5, .99]).tolist()
        if abs(residuals[1]) > .025 or max(abs(residuals[0]), abs(residuals[-1])) > .08:
            raise ValueError(f"{name} has an unexplained coordinate mismatch: {residuals}")
        report[name] = {"bounds": [np.nanmin(xyz, 0).tolist(), np.nanmax(xyz, 0).tolist()],
                        "core_count": len(core), "nearest_vertex_xy_p95_m": float(np.quantile(distance, .95)),
                        "z_residual_p01_p50_p99_m": residuals,
                        "z_residual_min_max_m": [float(residual.min()), float(residual.max())]}
    return report


def crop_points(points, grid, observed):
    rows, cols = grid.indices(points[:, :2])
    valid = grid.contains_indices(rows, cols)
    indices = np.flatnonzero(valid)
    return points[indices[observed[rows[valid], cols[valid]]]]


def uav_visibility(grid, start, goal, seed, *, mode="forward_recon", scan_fraction=.75, surface=None):
    """Use the project flight geometry and 2.5D ray caster with an explicit scan budget."""
    from path_meanflow.geometry.raster import path_pixels
    from path_meanflow.perception.uav_survey import _survey_coverage_route, _survey_disk_and_rays, _survey_scan

    endpoints = np.asarray([start, goal], dtype=np.float64)
    route = _survey_coverage_route(mode, grid.bounds, endpoints, np.random.default_rng(seed))
    route = route[:max(1, int(np.ceil(len(route)*scan_fraction)))]
    rows, cols = path_pixels(route, grid.elevation.shape, grid.bounds, grid.resolution)
    observed = np.zeros(grid.elevation.shape, bool)
    ray_geometry = _survey_disk_and_rays(3.6, grid.resolution, len(grid.x))
    terrain = grid.elevation if surface is None else surface
    for row, col in zip(rows, cols):
        _survey_scan(observed, terrain, row, col, *ray_geometry)
    return observed, route


def _visible_ground(points, grid, observed):
    """Estimate elevation and normals from local planes through the observed returns."""
    if len(points) < 6:
        raise ValueError("Insufficient ground returns for visible normals")
    positions = grid.centers[observed]
    _, neighbors = cKDTree(points[:, :2]).query(positions, k=min(20, len(points)))
    samples = points[neighbors]
    xy = samples[..., :2] - positions[:, None]
    design = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], axis=2)
    # Small independent least squares. Batched pseudoinverse handles rank loss
    # on the outermost UAV rays without injecting hidden terrain values.
    coeff = (np.linalg.pinv(design) @ samples[..., 2:3])[..., 0]
    normal = np.column_stack([-coeff[:, 0], -coeff[:, 1], np.ones(len(coeff))])
    elevation = np.full(observed.shape, np.nan, dtype=np.float32)
    normals = np.zeros((*observed.shape, 3), dtype=np.float32)
    normals[observed] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    elevation[observed] = coeff[:, 2]
    return elevation, normals


@dataclass
class Scene:
    grid: Grid
    observed: np.ndarray
    obstacle_mask: np.ndarray
    obstacle_height: np.ndarray
    raw_segmentation: np.ndarray
    synthetic_hits: dict
    points: np.ndarray
    uav_route: np.ndarray
    terrain: tuple
    metadata: dict

    def planning_task(self, task_id, start, goal):
        from baselines.common import PlanningTask
        from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle

        elevation, normals = self.terrain
        mask = erode_mask_for_vehicle(self.observed & ~self.obstacle_mask, resolution=self.grid.resolution)
        return PlanningTask(environment="map_my", path_id=task_id, start=np.asarray(start, dtype=np.float32),
                            goal=np.asarray(goal, dtype=np.float32), expert_path=None,
                            elevation=elevation, normals=np.where(mask[..., None] > 0, normals, 0),
                            mask=mask, occupancy=~self.observed | self.obstacle_mask, cost_map=None,
                            mask_metadata=self.metadata, measured_world_normals=normals)

    def controller_occupancy(self, obstacles, resolution):
        """Rasterize the observed hits at the controller's collision-check resolution."""
        ratio = self.grid.resolution / resolution
        scale = round(ratio)
        if scale < 1 or not np.isclose(ratio, scale):
            raise ValueError("Costmap resolution must subdivide the observation cells")
        observed = self.observed.repeat(scale, 0).repeat(scale, 1)
        xmin, _, ymin, _ = self.grid.bounds
        x = xmin + (np.arange(observed.shape[1]) + .5)*resolution
        y = ymin + (np.arange(observed.shape[0]) + .5)*resolution
        fine = Grid(x, y, None, None, resolution)
        measured = self.obstacle_mask.copy()
        solids = np.zeros(observed.shape, bool)
        for solid in obstacles:
            if self.synthetic_hits[solid.name]:
                measured &= ~footprint(solid, self.grid, conservative=True)
                solids |= footprint(solid, fine, conservative=True)
        occupied = measured.repeat(scale, 0).repeat(scale, 1) | solids
        return np.where(observed, np.where(occupied, 100, 0), -1).astype(np.int8)


def build_scene(grid, base_points, obstacles, start, goal, *, mode="uav", survey_seed=0,
                route_mode="forward_recon", scan_fraction=.75):
    from path_meanflow.geometry.pointcloud_seg import segment_pointcloud_obstacles

    synthetic = synthesize_obstacle_pointcloud(obstacles, grid)
    if mode == "uav":
        surface = grid.elevation.copy()
        for solid in obstacles:
            occupied = footprint(solid, grid, conservative=True)
            surface[occupied] = np.maximum(surface[occupied], solid.top)
        observed, route = uav_visibility(grid, start, goal, survey_seed, mode=route_mode,
                                         scan_fraction=scan_fraction, surface=surface)
    elif mode == "full":
        observed, route = np.ones(grid.elevation.shape, bool), np.empty((0, 2))
    else:
        raise ValueError(f"Unknown observation mode {mode}")
    ground_returns = crop_points(base_points, grid, observed)
    captured_surface = crop_points(synthetic, grid, observed)
    ground_z = grid.height_at(*np.clip(captured_surface[:, :2],
                                     [grid.x[0], grid.y[0]], [grid.x[-1], grid.y[-1]]).T)
    captured_surface = captured_surface[captured_surface[:, 2] >= ground_z]
    merged = np.concatenate([ground_returns, captured_surface])
    # Full scene mode keeps the PCD pad for the cloth fit. UAV mode only uses returns
    # in the observed cells and does not pad with unseen terrain.
    cloud = np.concatenate([base_points, captured_surface]) if mode == "full" else merged
    segmented = segment_pointcloud_obstacles(cloud, bounds=grid.bounds, resolution=grid.resolution)
    raw = (segmented["obstacle_mask"] > .5) & observed
    labeled = cloud[segmented["is_obstacle_point"]]
    # Reject cloth false positives on the verified bare-earth mesh. The grid
    # elevation is a registration reference for classification, not a model input.
    rows, cols = grid.indices(labeled[:, :2])
    valid = grid.contains_indices(rows, cols)
    labeled, rows, cols = labeled[valid], rows[valid], cols[valid]
    height = labeled[:, 2] - grid.height_at(*np.clip(labeled[:, :2],
                                                 [grid.x[0], grid.y[0]], [grid.x[-1], grid.y[-1]]).T)
    elevated = height > .22
    obstacle_height = np.zeros(observed.shape, np.float32)
    np.maximum.at(obstacle_height, (rows[elevated], cols[elevated]), height[elevated])
    obstacle_mask = (obstacle_height > 0) & observed
    hits = {}
    for solid in obstacles:
        inside = solid.signed_distance(labeled[:, :2]) <= 1e-7
        hits[solid.name] = int(np.count_nonzero(inside & elevated))
        if hits[solid.name]:
            # Fill interior cells of a detected static solid within the survey
            # footprint. Exact rasterization prevents subcell SDF/costmap offsets.
            support = footprint(solid, grid, conservative=True) & observed
            obstacle_mask |= support
            obstacle_height[support] = np.maximum(
                obstacle_height[support], solid.top - grid.elevation[support])
    terrain = _visible_ground(ground_returns, grid, observed)
    metadata = {"mode": mode, "survey_seed": survey_seed, "route_mode": route_mode, "scans": len(route),
                "observed_fraction": float(observed.mean()), "surface_points_observed": len(captured_surface),
                "ground_points_observed": len(ground_returns), "pcseg": segmented["metadata"]}
    return Scene(grid, observed, obstacle_mask, obstacle_height, raw, hits, merged, route, terrain, metadata)
