"""Convert measured GridMaps into the map layout used by the checkpoint."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG
from path_meanflow.perception.raster_inputs import erode_mask_for_vehicle

TERRAIN_LAYERS = ("elevation", "normal_x", "normal_y", "normal_z", "obstacle_mask")


@dataclass
class TerrainMap:
    layers: dict
    x: np.ndarray
    y: np.ndarray
    frame_id: str
    stamp: float = 0.0
    resolution: float = None

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        for axis in (self.x, self.y):
            if axis.ndim != 1 or axis.size < 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("Map axes must be finite, strictly increasing cell-center coordinates")
        if self.resolution is None:
            spacing = [np.diff(axis)[0] for axis in (self.x, self.y) if axis.size > 1]
            if not spacing:
                raise ValueError("A single-cell map must specify its resolution")
            self.resolution = float(spacing[0])
        self.resolution = float(self.resolution)
        if not np.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("Map resolution must be positive and finite")
        for axis in (self.x, self.y):
            if not np.allclose(np.diff(axis), self.resolution, rtol=1e-6, atol=1e-8):
                raise ValueError("Map cells must use one regular x/y resolution")
        for name in TERRAIN_LAYERS:
            if name not in self.layers:
                raise ValueError(f"Map is missing required layer {name!r}")
            if np.asarray(self.layers[name]).shape != (len(self.y), len(self.x)):
                raise ValueError(f"Layer {name!r} has a different map shape")
        if not self.frame_id:
            raise ValueError("Map frame_id must be set")

    @classmethod
    def from_npz(cls, filename):
        with np.load(Path(filename), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            layers = {name: np.asarray(data[name]) for name in data.files if name not in ("x", "y", "metadata_json")}
            return cls(layers, data["x"], data["y"], metadata["frame_id"], float(metadata.get("stamp", 0)))

    def crop(self, center_xy, *, vehicle_radius_meters=SAFETY_COST_CONFIG.vehicle_radius_meters):
        """Resample a world-axis 20 m window; unknown support stays forbidden."""
        center = np.asarray(center_xy, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("center_xy must contain two finite coordinates")
        coordinates = -MAP_CONFIG.half_extent + (np.arange(MAP_CONFIG.grid_size) + 0.5) * MAP_RESOLUTION
        xx, yy = np.meshgrid(coordinates + center[0], coordinates + center[1])
        query = np.stack((yy, xx), axis=-1)
        normals = np.stack([self.layers[name] for name in ("normal_x", "normal_y", "normal_z")], axis=-1)
        elevation = np.asarray(self.layers["elevation"])
        obstacle = np.asarray(self.layers["obstacle_mask"])
        normal_length = np.linalg.norm(normals, axis=-1)
        measured = (
            np.isfinite(elevation) & np.isfinite(normals).all(axis=-1)
            & (normal_length > 1e-6) & np.isfinite(obstacle)
        )
        normals = np.where(measured[..., None], normals / np.maximum(normal_length[..., None], 1e-6), 0)

        def sample(values):
            return RegularGridInterpolator(
                (self.y, self.x), values, method="linear", bounds_error=False, fill_value=0,
            )(query)

        # A measured obstacle may contribute its physical slope at a raster
        # interpolation boundary. It still excludes the vehicle footprint.
        free = sample((measured & (obstacle <= 0.5)).astype(np.float32)) > 0.999
        measured_support = sample(measured.astype(np.float32)) > 0.999
        sampled_normals = sample(normals).astype(np.float32)
        sampled_length = np.linalg.norm(sampled_normals, axis=-1)
        measured_support &= sampled_length > 1e-6
        sampled_normals = np.where(
            measured_support[..., None], sampled_normals / np.maximum(sampled_length[..., None], 1e-6),
            np.array([0, 0, 1], dtype=np.float32),
        )
        mask = erode_mask_for_vehicle(free & measured_support, vehicle_radius_meters=vehicle_radius_meters, resolution=MAP_RESOLUTION)
        return sampled_normals.astype(np.float32), mask


def terrain_from_grid_map(message):
    """Decode grid_map row/column storage and its circular-buffer indices."""
    if not message.layers or len(message.layers) != len(message.data):
        raise ValueError("GridMap layer names and arrays must have equal nonzero lengths")
    orientation = message.info.pose.orientation
    if abs(orientation.x) + abs(orientation.y) + abs(orientation.z) > 1e-6:
        raise ValueError("The terrain GridMap must have axes aligned with its header frame")
    layers = {}
    for name, data in zip(message.layers, message.data):
        if len(data.layout.dim) != 2:
            raise ValueError("GridMap layers must have two dimensions")
        outer, inner = data.layout.dim
        if outer.label == "column_index":
            rows, cols, order = int(inner.size), int(outer.size), "F"
        elif outer.label == "row_index":
            rows, cols, order = int(outer.size), int(inner.size), "C"
        else:
            raise ValueError(f"Unsupported GridMap storage label {outer.label!r}")
        offset = int(data.layout.data_offset)
        values = np.asarray(data.data, dtype=np.float32)[offset:offset + rows * cols]
        if values.size != rows * cols:
            raise ValueError("GridMap layer has incomplete data")
        buffer = values.reshape((rows, cols), order=order)
        logical = np.roll(buffer, (-int(message.outer_start_index), -int(message.inner_start_index)), axis=(0, 1))
        layers[str(name)] = logical[::-1, ::-1].T.copy()
    shape = next(iter(layers.values())).shape
    resolution = float(message.info.resolution)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("GridMap resolution must be positive and finite")
    if not np.allclose([message.info.length_x, message.info.length_y],
                       np.array([shape[1], shape[0]]) * resolution, rtol=1e-6, atol=1e-8):
        raise ValueError("GridMap geometry does not match its array dimensions")
    x = message.info.pose.position.x - message.info.length_x / 2 + (np.arange(shape[1]) + 0.5) * resolution
    y = message.info.pose.position.y - message.info.length_y / 2 + (np.arange(shape[0]) + 0.5) * resolution
    stamp = message.info.header.stamp.to_sec()
    return TerrainMap(layers, x, y, message.info.header.frame_id, stamp, resolution)


def terrain_to_grid_map(terrain):
    """Encode an axis-aligned map with a zero circular-buffer start index."""
    import rospy
    from grid_map_msgs.msg import GridMap
    from std_msgs.msg import Float32MultiArray, MultiArrayDimension

    message = GridMap()
    message.info.header.frame_id = terrain.frame_id
    message.info.header.stamp = rospy.Time.from_sec(terrain.stamp)
    message.info.resolution = terrain.resolution
    message.info.length_x = len(terrain.x) * terrain.resolution
    message.info.length_y = len(terrain.y) * terrain.resolution
    message.info.pose.position.x = float((terrain.x[0] + terrain.x[-1]) / 2)
    message.info.pose.position.y = float((terrain.y[0] + terrain.y[-1]) / 2)
    message.info.pose.orientation.w = 1
    message.layers = list(terrain.layers)
    message.basic_layers = list(TERRAIN_LAYERS)
    for name in message.layers:
        # grid_map matrix rows descend along world x, columns along world y.
        matrix = np.asarray(terrain.layers[name], dtype=np.float32).T[::-1, ::-1]
        rows, columns = matrix.shape
        array = Float32MultiArray()
        array.layout.dim = [
            MultiArrayDimension(label="column_index", size=columns, stride=rows * columns),
            MultiArrayDimension(label="row_index", size=rows, stride=rows),
        ]
        array.data = matrix.flatten(order="F").tolist()
        message.data.append(array)
    return message
