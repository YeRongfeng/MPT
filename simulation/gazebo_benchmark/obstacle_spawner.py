"""One solid geometry shared by Gazebo, point sampling and the scene raster."""

from dataclasses import dataclass
from itertools import product
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt, label


@dataclass(frozen=True)
class Obstacle:
    name: str
    kind: str
    x: float
    y: float
    ground_z: float
    width: float
    depth: float
    height: float

    @property
    def bottom(self):
        return self.ground_z - 0.05

    @property
    def top(self):
        return self.bottom + self.height

    def signed_distance(self, xy):
        offset = np.abs(np.asarray(xy) - [self.x, self.y])
        if self.kind == "cylinder":
            return np.linalg.norm(offset, axis=-1) - self.width / 2
        delta = offset - np.array([self.width, self.depth]) / 2
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)

    def sdf(self):
        sdf = ET.Element("sdf", version="1.6")
        model = ET.SubElement(sdf, "model", name=self.name)
        ET.SubElement(model, "static").text = "true"
        link = ET.SubElement(model, "link", name="solid")
        for part in ("collision", "visual"):
            node = ET.SubElement(link, part, name=part)
            geometry = ET.SubElement(ET.SubElement(node, "geometry"), self.kind)
            if self.kind == "box":
                ET.SubElement(geometry, "size").text = f"{self.width} {self.depth} {self.height}"
            else:
                ET.SubElement(geometry, "radius").text = str(self.width / 2)
                ET.SubElement(geometry, "length").text = str(self.height)
            if part == "visual":
                material = ET.SubElement(node, "material")
                ET.SubElement(material, "ambient").text = "0.45 0.24 0.10 1"
                ET.SubElement(material, "diffuse").text = "0.55 0.30 0.12 1"
        sensor = ET.SubElement(link, "sensor", name="contact", type="contact")
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "100"
        ET.SubElement(ET.SubElement(sensor, "contact"), "collision").text = "collision"
        plugin = ET.SubElement(sensor, "plugin", name="robot_contacts", filename="libgazebo_ros_bumper.so")
        ET.SubElement(plugin, "bumperTopicName").text = f"/gazebo_benchmark/contacts/{self.name}"
        ET.SubElement(plugin, "frameName").text = "world"
        return ET.tostring(sdf, encoding="unicode")


def footprint(obstacle, grid, *, conservative=False):
    xy = grid.centers
    radius = obstacle.width / 2
    if conservative:
        offset = np.maximum(np.abs(xy - [obstacle.x, obstacle.y]) - grid.resolution / 2, 0)
        if obstacle.kind == "cylinder":
            return np.linalg.norm(offset, axis=-1) < radius
        return (offset[..., 0] < radius) & (offset[..., 1] < obstacle.depth / 2)
    return obstacle.signed_distance(xy) <= 0


def gentle_corridor(grid, free, start, goal, radius=0.40, slope_limit=32.0):
    slope = np.degrees(np.arccos(np.clip(grid.normals[..., 2], -1, 1)))
    allowed = free & (slope <= slope_limit)
    clearance = distance_transform_edt(np.pad(allowed, 1))[1:-1, 1:-1] * grid.resolution
    components, _ = label(allowed & (clearance > radius + 1e-8))
    (r0, r1), (c0, c1) = grid.indices([start[:2], goal[:2]])
    return bool(components[r0, c0] and components[r0, c0] == components[r1, c1])


def place_obstacles(grid, specs, start, goal, *, base_obstacles=None):
    """Validate each candidate as a whole and raise on an inadmissible placement."""
    free = (np.ones(grid.elevation.shape, bool) if base_obstacles is None
            else ~np.asarray(base_obstacles, dtype=bool))
    obstacles = []
    xmin, xmax, ymin, ymax = grid.bounds
    for name, kind, x, y, width, depth, height in specs:
        if (kind not in ("box", "cylinder") or width <= 0 or depth <= 0
                or not 1 <= height <= 1.5 or (kind == "cylinder" and width != depth)):
            raise ValueError(f"Invalid solid geometry for {name}")
        if not (xmin < x - width/2 < x + width/2 < xmax and ymin < y - depth/2 < y + depth/2 < ymax):
            raise ValueError(f"{name} crosses the scene boundary")
        solid = Obstacle(name, kind, x, y, float(grid.height_at(x, y)), width, depth, height)
        for pose, sign in ((start, 1), (goal, -1)):
            direction = np.array([np.cos(pose[2]), np.sin(pose[2])])
            corridor = np.asarray(pose[:2]) + np.linspace(0, 0.80, 81)[:, None] * sign * direction
            if solid.signed_distance(corridor).min() < 1.805:
                raise ValueError(f"{name} intersects endpoint protection")
        occupied = footprint(solid, grid, conservative=True)
        if (occupied & ~free).any():
            raise ValueError(f"{name} overlaps occupied terrain")
        free &= ~occupied
        if not gentle_corridor(grid, free, start, goal):
            raise ValueError(f"{name} removes the 0.40 m / 32 degree corridor")
        obstacles.append(solid)
    return obstacles


def sample_obstacles(grid, candidates, count, start, goal, *, base_obstacles=None):
    """Accept complete geometries from a caller's ordered, finite candidate sample."""
    if count == 0:
        return []
    accepted = []
    for spec in candidates:
        try:
            obstacles = place_obstacles(grid, [*accepted, spec], start, goal,
                                        base_obstacles=base_obstacles)
        except ValueError:
            continue
        accepted.append(spec)
        if len(accepted) == count:
            return obstacles
    raise ValueError(f"Placed {len(accepted)} of {count} complete obstacles")


def obstacle_surface(solid, step=0.065):
    def axis(length):
        return np.linspace(-length/2, length/2, int(np.ceil(length/step)) + 1)

    z = axis(solid.height) + (solid.top + solid.bottom)/2
    if solid.kind == "box":
        x, y = axis(solid.width), axis(solid.depth)
        faces = [np.array(list(product(x, y, [z[0], z[-1]]))),
                 np.array(list(product(x, [y[0], y[-1]], z))),
                 np.array(list(product([x[0], x[-1]], y, z)))]
    else:
        radius = solid.width / 2
        rings = np.linspace(0, radius, int(np.ceil(radius/step)) + 1)
        faces = []
        for r in rings:
            theta = np.linspace(0, 2*np.pi, max(1, int(np.ceil(2*np.pi*r/step))), endpoint=False)
            heights = z if r == radius else [z[0], z[-1]]
            faces.append(np.array([(r*np.cos(a), r*np.sin(a), h) for a, h in product(theta, heights)]))
    return np.unique(np.concatenate(faces), axis=0) + [solid.x, solid.y, 0]


def synthesize_obstacle_pointcloud(obstacles, grid, *, step=0.065):
    """Sample the exact SDF surfaces, including the embedded underside."""
    if step <= 0:
        raise ValueError("Surface spacing must be positive")
    for solid in obstacles:
        if not np.isclose(solid.ground_z, grid.height_at(solid.x, solid.y)):
            raise ValueError(f"{solid.name} disagrees with the scene elevation")
    return np.concatenate([obstacle_surface(solid, step) for solid in obstacles]) if obstacles else np.empty((0, 3))


def _world_models():
    import rospy
    from gazebo_msgs.srv import GetWorldProperties

    response = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)()
    if not response.success:
        raise RuntimeError(response.status_message)
    return set(response.model_names)


def verify_obstacles(obstacles):
    import rospy
    from gazebo_msgs.srv import GetModelState

    models = _world_models()
    state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    verified = {}
    for solid in obstacles:
        if solid.name not in models:
            raise RuntimeError(f"Gazebo is missing {solid.name}")
        response = state(solid.name, "world")
        position = response.pose.position
        xyz = [position.x, position.y, position.z]
        if not response.success or not np.allclose(xyz, [solid.x, solid.y, (solid.bottom+solid.top)/2], atol=1e-5):
            raise RuntimeError(f"Gazebo pose differs for {solid.name}: {xyz}")
        verified[solid.name] = xyz
    return verified


def spawn_obstacles(obstacles):
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Pose, Point, Quaternion

    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=15)
    spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    created = []
    try:
        for solid in obstacles:
            pose = Pose(Point(solid.x, solid.y, (solid.bottom+solid.top)/2), Quaternion(w=1))
            result = spawn(solid.name, solid.sdf(), "", pose, "world")
            if not result.success:
                raise RuntimeError(result.status_message)
            created.append(solid.name)
        return verify_obstacles(obstacles)
    except Exception:
        clear_obstacles(created)
        raise


def clear_obstacles(names):
    import rospy
    from gazebo_msgs.srv import DeleteModel

    names = set(names)
    delete = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
    for name in names & _world_models():
        result = delete(name)
        if not result.success:
            raise RuntimeError(result.status_message)
    if names & _world_models():
        raise RuntimeError("Gazebo retained a deleted solid")
