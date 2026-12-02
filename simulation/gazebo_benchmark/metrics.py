"""Closed-loop metrics from time-stamped world-frame Gazebo poses."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .obstacle_spawner import Obstacle, obstacle_surface


def lateral_distance(points, path):
    positions = np.asarray(points)[..., :2]
    start = np.asarray(path)[:-1, :2]
    delta = np.asarray(path)[1:, :2] - start
    length_squared = np.sum(delta**2, axis=1)
    result = []
    for batch in np.array_split(positions, max(1, (len(positions)+127)//128)):
        offset = batch[:, None, :] - start
        fractions = np.sum(offset * delta, axis=2) / np.maximum(length_squared, 1e-15)
        distance = offset - np.clip(fractions, 0, 1)[..., None]*delta
        result.extend(np.sqrt(np.min(np.sum(distance**2, axis=2), axis=1)))
    return np.array(result)


def tilt_degrees(roll, pitch):
    return np.rad2deg(np.arccos(np.clip(np.cos(roll)*np.cos(pitch), -1, 1)))


def _sdf(points, kind, dimensions):
    if kind == "box":
        d = np.abs(points) - np.asarray(dimensions)/2
    else:
        radius, length = dimensions
        d = np.stack([np.linalg.norm(points[..., :2], axis=-1)-radius,
                      np.abs(points[..., 2])-length/2], axis=-1)
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)


@dataclass
class BodyPart:
    kind: str
    dimensions: tuple
    translation: np.ndarray
    rotation: np.ndarray

    @cached_property
    def surface(self):
        if self.kind == "box":
            width, depth, height = self.dimensions
        else:
            radius, height = self.dimensions
            width = depth = 2*radius
        part = Obstacle("envelope", self.kind, 0, 0, .05-height/2, width, depth, height)
        return obstacle_surface(part, .035) @ self.rotation.T + self.translation


def _transform(origin):
    values = {} if origin is None else origin.attrib
    xyz = np.fromstring(values.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(values.get("rpy", "0 0 0"), sep=" ")
    return xyz, Rotation.from_euler("xyz", rpy).as_matrix()


def scout_body(urdf: Path):
    """Transform collision primitives into base_link; wheel spin preserves the cylinders."""
    robot = ET.parse(urdf).getroot()
    transforms = {"base_link": (np.zeros(3), np.eye(3))}
    for _ in robot.findall("joint"):
        for joint in robot.findall("joint"):
            parent, child = (joint.find(t).get("link") for t in ("parent", "child"))
            if parent not in transforms or child in transforms:
                continue
            xyz, rot = _transform(joint.find("origin"))
            parent_xyz, parent_rot = transforms[parent]
            transforms[child] = parent_xyz + parent_rot @ xyz, parent_rot @ rot
    parts = []
    for link in robot.findall("link"):
        name = link.get("name")
        if name not in transforms:
            continue
        parent_xyz, parent_rot = transforms[name]
        for collision in link.findall("collision"):
            geo = collision.find("geometry")[0]
            if geo.tag == "box":
                dimensions = tuple(np.fromstring(geo.get("size"), sep=" "))
            elif geo.tag == "sphere" and float(geo.get("radius")) == 0:
                continue
            elif geo.tag == "cylinder":
                dimensions = float(geo.get("radius")), float(geo.get("length"))
            else:
                raise ValueError(f"Unsupported {name} collision primitive: {geo.tag}")
            xyz, rot = _transform(collision.find("origin"))
            parts.append(BodyPart(geo.tag, dimensions, parent_xyz + parent_rot @ xyz, parent_rot @ rot))
    if not parts:
        raise ValueError("No Scout collision geometry")
    return parts


class CollisionEnvelope:
    """Signed separation from both sampled surfaces of the actual collision primitives.

    Negative values indicate penetration. Gazebo contact depth can corroborate
    shallow contacts which fall between the 3.5 cm surface samples.
    """

    def __init__(self, body, obstacles):
        self.body = body
        self.vehicle_surface = np.concatenate([part.surface for part in body])
        self.obstacles = [(solid, obstacle_surface(solid, .035)) for solid in obstacles]

    def clearance(self, xyz, rpy):
        if not self.obstacles:
            return None
        rotation = Rotation.from_euler("xyz", rpy).as_matrix()
        vehicle = self.vehicle_surface @ rotation.T + xyz
        distance = np.inf
        for solid, surface in self.obstacles:
            dimensions = ((solid.width, solid.depth, solid.height) if solid.kind == "box"
                          else (solid.width/2, solid.height))
            center = [solid.x, solid.y, (solid.top+solid.bottom)/2]
            distance = min(distance, float(_sdf(vehicle-center, solid.kind, dimensions).min()))
            if distance > .05:
                continue
            local = (surface-xyz) @ rotation
            for part in self.body:
                points = (local-part.translation) @ part.rotation
                distance = min(distance, float(_sdf(points, part.kind, part.dimensions).min()))
        return distance


def immobile(times, xy, duration, displacement):
    first = np.searchsorted(times, times[-1]-duration, side="right") - 1
    if first < 0:
        return False
    window = np.asarray(xy)[first:]
    return bool(np.linalg.norm(window - window[0], axis=1).max() < displacement)


def _length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def summarize(samples, reference, goal, *, reason, plan_ms, setup_ms, contact_depth=0.0,
              position_tolerance=.35, yaw_tolerance=.35):
    values = np.array([[row[key] for key in ("stamp_s", "x", "y", "roll", "pitch", "yaw")]
                       for row in samples])
    times, x, y, roll, pitch, yaw = values.T
    xy = values[:, 1:3]
    lat = lateral_distance(xy, reference)
    tilt = tilt_degrees(roll, pitch)
    pos_err = float(np.hypot(x[-1]-goal[0], y[-1]-goal[1]))
    yaw_err = float(abs(np.arctan2(np.sin(yaw[-1]-goal[2]), np.cos(yaw[-1]-goal[2]))))
    clearances = [row["clearance_m"] for row in samples if row["clearance_m"] is not None]
    if contact_depth > 0:
        clearances.append(-contact_depth)
    min_clearance = min(clearances, default=None)
    collided = min_clearance is not None and min_clearance < -.002
    rollover = bool((tilt >= 90).any())
    return dict(arrived=bool(pos_err <= position_tolerance and yaw_err <= yaw_tolerance
                             and not collided and not rollover),
                final_pos_err_m=pos_err, final_yaw_err_rad=yaw_err,
                max_roll_deg=float(np.abs(np.rad2deg(roll)).max()),
                max_pitch_deg=float(np.abs(np.rad2deg(pitch)).max()), max_tilt_deg=float(tilt.max()),
                severe_tilt_gt45=bool((tilt > 45).any()), rollover_ge90=rollover,
                timeout_or_immob=reason in ("timeout", "immobile"), termination=reason,
                collision_with_spawned_obstacle=collided, collided=collided,
                min_obstacle_clearance_m=min_clearance, gazebo_contact_depth_m=contact_depth,
                track_err_mean_m=float(lat.mean()), track_err_rmse_m=float(np.sqrt(np.mean(lat**2))),
                track_err_max_m=float(lat.max()), exec_time_s=float(times[-1]-times[0]),
                plan_time_ms=plan_ms, setup_time_ms=setup_ms, path_length_m=_length(np.asarray(reference)[:, :2]),
                executed_length_m=_length(xy)), {"time_s": (times-times[0]).tolist(),
                                                  "lateral_error_m": lat.tolist(), "tilt_deg": tilt.tolist()}
