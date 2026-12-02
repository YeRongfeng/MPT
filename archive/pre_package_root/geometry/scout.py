"""Scout model geometry, independent of CAP and historical training labels.

Meters; body x is forward, y is left, z is up. The constants describe the
expanded scout_v2.xacro with its default accessories. They are verified against
that URDF by simulation.define_scout_constraints before producing new labels.
This module does not change the frozen training/evaluation defaults.
"""

from dataclasses import asdict, dataclass

import numpy as np


SCOUT_SUPPORT_SEMANTICS = "scout_com_contact_rectangle_true_yaw_full_normal_v1"
SCOUT_FOOTPRINT_SEMANTICS = "scout_six_xy_rectangles_cell_intersection_v1"
SCOUT_TRAINING_NORMAL_SEMANTICS = "undo_training_export_xy_negation_then_orient_full_normal_v1"


@dataclass(frozen=True)
class ScoutGeometry:
    mass_kg: float = 232.955
    com_base_xyz_m: tuple = (0.000614281728230774, 0.0, -0.008546189178167457)
    wheelbase_m: float = 0.498
    track_m: float = 0.58306
    wheel_radius_m: float = 0.16459
    wheel_width_m: float = 0.11653
    wheel_center_z_m: float = -0.0702
    chassis_length_m: float = 0.925
    chassis_width_m: float = 0.38
    crossbar_length_m: float = 0.925 / 6
    crossbar_width_m: float = 0.38 * 1.65

    @property
    def com_height_flat_ground_m(self):
        return self.com_base_xyz_m[2] - self.wheel_center_z_m + self.wheel_radius_m

    @property
    def contact_center_half_x_m(self):
        return self.wheelbase_m / 2

    @property
    def contact_center_half_y_m(self):
        return self.track_m / 2

    @property
    def footprint_rectangles_m(self):
        """Union of (xmin,xmax,ymin,ymax), not its larger bounding rectangle."""
        rectangles = [
            (-self.chassis_length_m / 2, self.chassis_length_m / 2,
             -self.chassis_width_m / 2, self.chassis_width_m / 2),
            (-self.crossbar_length_m / 2, self.crossbar_length_m / 2,
             -self.crossbar_width_m / 2, self.crossbar_width_m / 2),
        ]
        for x in (-self.wheelbase_m / 2, self.wheelbase_m / 2):
            for y in (-self.track_m / 2, self.track_m / 2):
                rectangles.append((x - self.wheel_radius_m, x + self.wheel_radius_m,
                                   y - self.wheel_width_m / 2, y + self.wheel_width_m / 2))
        return tuple(rectangles)

    def to_dict(self):
        return {
            **asdict(self),
            "com_height_flat_ground_m": self.com_height_flat_ground_m,
            "contact_center_half_x_m": self.contact_center_half_x_m,
            "contact_center_half_y_m": self.contact_center_half_y_m,
            "footprint_rectangles_m": self.footprint_rectangles_m,
        }


SCOUT_GEOMETRY = ScoutGeometry()


def orient_normals_upward(normals):
    """Flip the whole vector, not just nz; preserve the represented plane."""
    normals = np.asarray(normals, dtype=float)
    return normals * np.where(normals[..., 2:3] < 0, -1, 1)


def decode_saved_training_normals(stored_normals):
    """Undo the training generator's explicit nx/ny negation on export.

    terrain_dataset_generator.save_grid_map exports (-nx,-ny,nz). These are
    model features, not directly physical world-frame normals. Do NOT apply
    this decoder to the live Gazebo grid or already decoded physical normals.
    The original training inputs are left unchanged.
    """
    normals = np.asarray(stored_normals, dtype=float) * np.array([-1., -1., 1.])
    return orient_normals_upward(normals)


def support_margin(normals, yaw, geometry=SCOUT_GEOMETRY):
    """Signed COM gravity-projection margin in a local-plane support rectangle.

    yaw is the actual world-XY azimuth of the body x axis. The tangent frame
    preserves this azimuth, rather than projecting a horizontal heading hint
    (whose resulting azimuth changes on oblique slopes).
    Invalid/vertical normals are unsafe. Positive margin means quasi-static
    support only: no traction, dynamics, suspension or rough-contact guarantee.
    """
    normals = orient_normals_upward(normals)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = np.isfinite(normals).all(-1) & (norm[..., 0] > 1e-9)
    normals = normals / np.maximum(norm, 1e-9)
    nz = np.maximum(normals[..., 2], 1e-9)
    valid &= normals[..., 2] > 1e-6
    cos, sin = np.broadcast_arrays(np.cos(yaw), np.sin(yaw))
    dz = -(normals[..., 0] * cos + normals[..., 1] * sin) / nz
    cos, sin, dz = np.broadcast_arrays(cos, sin, dz)
    forward = np.stack([cos, sin, dz], axis=-1)
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    left = np.cross(normals, forward)
    h = geometry.com_height_flat_ground_m
    gx = geometry.com_base_xyz_m[0] - h * forward[..., 2] / nz
    gy = geometry.com_base_xyz_m[1] - h * left[..., 2] / nz
    margin = np.minimum(geometry.contact_center_half_x_m - np.abs(gx),
                        geometry.contact_center_half_y_m - np.abs(gy))
    return np.where(valid, margin, -np.inf)


def support_margin_torch(normals, yaw, geometry=SCOUT_GEOMETRY):
    """Differentiable counterpart with the same normal and yaw definitions."""
    import torch

    normals = normals * torch.where(normals[..., 2:3] < 0, -1, 1)
    norm = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
    valid = torch.isfinite(normals).all(-1) & (norm[..., 0] > 1e-9)
    normals = normals / norm.clamp_min(1e-9)
    nz = normals[..., 2].clamp_min(1e-9)
    valid = valid & (normals[..., 2] > 1e-6)
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    dz = -(normals[..., 0] * cos + normals[..., 1] * sin) / nz
    cos, sin, dz = torch.broadcast_tensors(cos, sin, dz)
    forward = torch.stack([cos, sin, dz], dim=-1)
    forward = forward / torch.linalg.vector_norm(forward, dim=-1, keepdim=True)
    left = torch.linalg.cross(normals.expand_as(forward), forward, dim=-1)
    h = geometry.com_height_flat_ground_m
    gx = geometry.com_base_xyz_m[0] - h * forward[..., 2] / nz
    gy = geometry.com_base_xyz_m[1] - h * left[..., 2] / nz
    margin = torch.minimum(geometry.contact_center_half_x_m - gx.abs(),
                           geometry.contact_center_half_y_m - gy.abs())
    return torch.where(valid, margin, torch.full_like(margin, -float("inf")))


def stability_yaw_map(normals, yaw_bins=36, geometry=SCOUT_GEOMETRY):
    """Return physical margin (m), not distance to an unsafe raster voxel."""
    angles = -np.pi + np.arange(yaw_bins) * (2 * np.pi / yaw_bins)
    return support_margin(np.asarray(normals)[..., None, :], angles, geometry)


def footprint_points(spacing_m=0.05, geometry=SCOUT_GEOMETRY):
    """Interior/boundary samples for plotting and point-based diagnostics."""
    points = []
    for xmin, xmax, ymin, ymax in geometry.footprint_rectangles_m:
        x = np.linspace(xmin, xmax, int(np.ceil((xmax - xmin) / spacing_m)) + 1)
        y = np.linspace(ymin, ymax, int(np.ceil((ymax - ymin) / spacing_m)) + 1)
        xx, yy = np.meshgrid(x, y)
        points.append(np.column_stack([xx.ravel(), yy.ravel()]))
    return np.concatenate(points)


def _footprint_extent(geometry, padding_m=0):
    rectangles = np.asarray(geometry.footprint_rectangles_m)
    return np.sqrt((np.maximum(np.abs(rectangles[:, 0]), np.abs(rectangles[:, 1])) + padding_m) ** 2
                   + (np.maximum(np.abs(rectangles[:, 2]), np.abs(rectangles[:, 3])) + padding_m) ** 2).max()


def _footprint_cell_hits(cell_xy, yaw, resolution, geometry, padding_m=0):
    """Exact SAT for cell centers relative to the actual vehicle pose."""
    xx, yy = cell_xy[..., 0], cell_xy[..., 1]
    cos, sin = np.cos(yaw), np.sin(yaw)
    covered = np.zeros(np.broadcast_shapes(xx.shape, np.shape(yaw)), dtype=bool)
    half_cell = resolution / 2
    for xmin, xmax, ymin, ymax in geometry.footprint_rectangles_m:
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        hx, hy = (xmax - xmin) / 2 + padding_m, (ymax - ymin) / 2 + padding_m
        dx, dy = xx - (cos * cx - sin * cy), yy - (sin * cx + cos * cy)
        cell_projected = half_cell * (np.abs(cos) + np.abs(sin))
        covered |= ((np.abs(cos * dx + sin * dy) <= hx + cell_projected + 1e-12)
                    & (np.abs(-sin * dx + cos * dy) <= hy + cell_projected + 1e-12)
                    & (np.abs(dx) <= half_cell + hx * np.abs(cos) + hy * np.abs(sin) + 1e-12)
                    & (np.abs(dy) <= half_cell + hx * np.abs(sin) + hy * np.abs(cos) + 1e-12))
    return covered


def footprint_raster(yaw, resolution, geometry=SCOUT_GEOMETRY):
    """Cells intersecting the rotated silhouette, via rectangle SAT tests.

    Cell interiors, not just their centers, are tested. This is conservative
    XY raster geometry; obstacle height and underbody clearance are unresolved.
    """
    extent = _footprint_extent(geometry)
    radius = int(np.ceil((extent + resolution / np.sqrt(2)) / resolution))
    offsets = np.arange(-radius, radius + 1) * resolution
    xx, yy = np.meshgrid(offsets, offsets)
    return _footprint_cell_hits(np.stack([xx, yy], -1), yaw, resolution, geometry)


def footprint_grid_cells(poses, grid_shape, origin_xy, resolution, *, padding_m=0,
                         geometry=SCOUT_GEOMETRY):
    """Intersect arbitrary XY/yaw poses without position/yaw quantization.

    origin_xy is the lower-left *edge* of the raster. Returns rows, columns,
    intersection masks and in-grid masks. Padding expands each body rectangle
    along its own axes; it is a conservative box buffer, not Euclidean distance.
    """
    poses = np.asarray(poses, dtype=float)
    origin = np.asarray(origin_xy)
    radius = int(np.ceil((_footprint_extent(geometry, padding_m) + resolution) / resolution))
    offsets = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(offsets, offsets)
    base = np.floor((poses[:, :2] - origin) / resolution).astype(int)
    cols = base[:, 0:1] + dx.ravel()
    rows = base[:, 1:2] + dy.ravel()
    relative = origin + (np.stack([cols, rows], -1) + .5) * resolution - poses[:, None, :2]
    covered = _footprint_cell_hits(relative, poses[:, 2:3], resolution, geometry, padding_m)
    inside = (rows >= 0) & (rows < grid_shape[0]) & (cols >= 0) & (cols < grid_shape[1])
    return rows, cols, covered, inside


def footprint_yaw_map(free_mask, resolution, yaw_bins=36, geometry=SCOUT_GEOMETRY):
    """Known-free body poses; outside/unknown/obstacle cells are not free."""
    from scipy.ndimage import binary_erosion

    free_mask = np.asarray(free_mask, dtype=bool)
    return np.stack([
        binary_erosion(free_mask, structure=footprint_raster(yaw, resolution, geometry),
                       border_value=0)
        for yaw in -np.pi + np.arange(yaw_bins) * (2 * np.pi / yaw_bins)
    ], axis=-1)
