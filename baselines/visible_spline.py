"""Boundary-constrained geometric post-processing using the visible raster."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from baselines.common import resample_xy
from path_meanflow.config import MAP_CONFIG, MAP_RESOLUTION, SAFETY_COST_CONFIG
from path_meanflow.geometry.boundary_path import (
    FirstOrderBoundaryConstrainedBSpline, _basis_derivatives,
)
from path_meanflow.physics.sampling import _safe_map_bounds

RADIUS = 0.20
CURVATURE_LIMIT = 1.6
FIXED = np.array([0, 1, 24, 25])
ORIGIN = np.asarray(MAP_CONFIG.origin_xy)
XMIN, XMAX, YMIN, YMAX = _safe_map_bounds(
    MAP_CONFIG.cost_map_info(), SAFETY_COST_CONFIG.boundary_safe_pixels,
)
BOX_LOWER, BOX_UPPER = np.array([XMIN, YMIN]), np.array([XMAX, YMAX])
BOX_GRADIENT = np.vstack((np.eye(2), -np.eye(2)))


@lru_cache(maxsize=3)
def _spline_basis(count):
    cls = FirstOrderBoundaryConstrainedBSpline
    b, d, dd, knots = _basis_derivatives(count, cls.num_control_points, cls.degree)
    return b, d, dd, cls.degree / (knots[cls.degree + 1] - knots[cls.degree])


class VisibleClearance:
    """ESDF in metres with exact raster-cell clearance for candidate acceptance."""

    def __init__(self, obstacle, center_mask):
        self.obstacle = np.asarray(obstacle, dtype=bool)
        self.allowed = np.asarray(center_mask) > 0.5
        self.size = np.array(self.allowed.shape[::-1])
        # Distance to cell centers, shifted toward the cell face for optimization.
        field = np.full(self.allowed.shape, 2.0)
        self.tree = None
        if self.obstacle.any():
            field = distance_transform_edt(~self.obstacle, sampling=MAP_RESOLUTION)
            field -= distance_transform_edt(self.obstacle, sampling=MAP_RESOLUTION)
            field -= np.where(self.obstacle, -0.5, 0.5) * MAP_RESOLUTION
            obstacle_yx = np.argwhere(self.obstacle)
            self.tree = cKDTree(ORIGIN + (obstacle_yx[:, ::-1] + 0.5) * MAP_RESOLUTION)
        # Penalize unknown/invalid configuration cells independently of physical returns.
        support = np.pad(self.allowed, 1, constant_values=False)
        signed = distance_transform_edt(support) - distance_transform_edt(~support)
        self.fields = np.stack((field, signed[1:-1, 1:-1] * MAP_RESOLUTION))

    def sample(self, xy):
        """Bilinear scalar values and their exact spatial gradients."""
        cell = (xy - ORIGIN) / MAP_RESOLUTION - 0.5
        clipped = np.clip(cell, 0.0, self.size - 1.000001)
        x, y = np.floor(clipped).astype(int).T
        u, v = (clipped - np.column_stack((x, y))).T
        a, b = self.fields[:, y, x], self.fields[:, y, x + 1]
        c, d = self.fields[:, y + 1, x], self.fields[:, y + 1, x + 1]
        value = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v
        gradient = np.stack(((b - a) * (1 - v) + (d - c) * v,
                             (c - a) * (1 - u) + (d - b) * u), axis=-1) / MAP_RESOLUTION
        faces = np.column_stack((xy - BOX_LOWER, BOX_UPPER - xy))
        closest = faces.argmin(axis=-1)
        box_distance = faces[np.arange(len(xy)), closest]
        box_active = box_distance < value[1]
        value[1, box_active] = box_distance[box_active]
        gradient[1, box_active] = BOX_GRADIENT[closest[box_active]]
        return value, gradient

    def safe(self, xy):
        if not ((xy >= BOX_LOWER) & (xy <= BOX_UPPER)).all():
            return False
        cell = np.floor((xy - ORIGIN) / MAP_RESOLUTION).astype(int)
        if not ((cell >= 0) & (cell < self.size)).all():
            return False
        if not self.allowed[cell[:, 1], cell[:, 0]].all():
            return False
        if self.tree is None:
            return True
        # Every cell whose square could be within the footprint lies in this ball.
        near = self.tree.query_ball_point(xy, RADIUS + MAP_RESOLUTION / np.sqrt(2))
        for point, neighbors in zip(xy, near):
            if neighbors:
                delta = np.maximum(np.abs(point - self.tree.data[neighbors]) - MAP_RESOLUTION / 2, 0)
                if np.any(np.sum(delta ** 2, axis=1) < (RADIUS - 1e-7) ** 2):
                    return False
        return True


def _geometry(controls, basis):
    b, d, dd, _ = basis
    xy, first, second = b @ controls, d @ controls, dd @ controls
    speed_sq = np.sum(first * first, axis=1)
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    curvature = cross / np.maximum(speed_sq, 1e-12) ** 1.5
    return xy, first, second, speed_sq, cross, curvature


def _curvature_partials(first, second, speed_sq, cross):
    scale = speed_sq ** 1.5
    first_grad = (second[:, ::-1] * [1, -1] / scale[:, None]
                  - 3 * (cross / speed_sq ** 2.5)[:, None] * first)
    second_grad = first[:, ::-1] * [-1, 1] / scale[:, None]
    return first_grad, second_grad


def _constrained_refinement(seed, basis, clearance, chord):
    """Minimize curvature excess while enforcing visible ESDF inequalities."""
    b, d, dd, _ = basis
    free_b, free_d, free_dd = b[:, 2:-2], d[:, 2:-2], dd[:, 2:-2]
    controls = seed.copy()
    reference, *_, seed_curvature = _geometry(controls, basis)
    target = 1.56  # Leave room for the denser independent curvature check.
    initial = np.r_[controls[2:-2].ravel(), max(0, np.max(np.abs(seed_curvature)) - target)]
    zero, one = np.zeros((len(b), 1)), np.ones((len(b), 1))
    previous = result = None

    def terms(flat):
        nonlocal previous, result
        if previous is not None and np.array_equal(flat, previous):
            return result
        controls[2:-2] = flat[:-1].reshape(-1, 2)
        xy, first, second, speed_sq, cross, curvature = _geometry(controls, basis)
        values, spatial = clearance.sample(xy)
        gradient_first, gradient_second = _curvature_partials(first, second, np.maximum(speed_sq, 1e-12), cross)
        curvature_grad = (free_d[..., None] * gradient_first[:, None]
                          + free_dd[..., None] * gradient_second[:, None]).reshape(len(b), -1)
        esdf_grad = (free_b[None, ..., None] * spatial[:, :, None]).reshape(2, len(b), -1)
        speed_grad = 2 * (free_d[..., None] * first[:, None]).reshape(len(b), -1) / chord**2
        constraints = np.concatenate((values[0] - 0.207, values[1] - 0.025,
                                      target + flat[-1] - curvature, target + flat[-1] + curvature,
                                      speed_sq / chord**2 - 0.19**2))
        jacobian = np.vstack((np.hstack((esdf_grad[0], zero)), np.hstack((esdf_grad[1], zero)),
                              np.hstack((-curvature_grad, one)), np.hstack((curvature_grad, one)),
                              np.hstack((speed_grad, zero))))
        residual = xy - reference
        cost = flat[-1] + 0.09 * np.mean(residual**2)
        cost_grad = np.r_[0.09 * (free_b.T @ residual).ravel() / len(b), 1]
        previous = flat.copy()
        result = cost, cost_grad, constraints, jacobian
        return result

    solved = minimize(
        lambda x: terms(x)[:2], initial, method="SLSQP", jac=True,
        bounds=[(None, None)] * (len(initial) - 1) + [(0, None)],
        constraints=[dict(type="ineq", fun=lambda x: terms(x)[2], jac=lambda x: terms(x)[3])],
        options={"maxiter": 100, "ftol": 1e-8},
    )
    return solved.x[:-1]


def _segment_thirds(xy):
    return (xy[:-1, None] + np.diff(xy, axis=0)[:, None] * np.array([1/3, 2/3])[None, :, None]).reshape(-1, 2)


def _start_turn(path, pose, safe):
    """Join a nearby raw path sample with a forward circular arc and tangent line."""
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    direction = np.array([np.cos(pose[2]), np.sin(pose[2])])
    normal = direction[::-1] * [-1, 1]
    tail = min(4.0, distances[-1] * 0.36)
    if tail < 0.5:
        return path
    best = None
    best_cost = np.inf
    for index in np.unique(np.searchsorted(distances, np.linspace(tail / 3, tail, 5))):
        target = path[index]
        outgoing = path[index + 1] - target
        heading = np.arctan2(outgoing[1], outgoing[0])
        for radius in (0.70, 0.95):
            for sign in (-1, 1):
                center = pose[:2] + sign * radius * normal
                vector = target - center
                offset = np.linalg.norm(vector)
                if offset <= radius + 1e-6:
                    continue
                end_angle = np.arctan2(vector[1], vector[0]) - sign * np.arccos(radius / offset)
                start_angle = pose[2] - sign * np.pi / 2
                rotation = (sign * (end_angle - start_angle)) % (2 * np.pi)
                angles = start_angle + sign * np.linspace(0, rotation, 1 + int(np.ceil(radius * rotation / .035)))
                arc = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
                length = np.linalg.norm(target - arc[-1])
                angular_error = np.arctan2(np.sin(end_angle + sign * np.pi / 2 - heading),
                                           np.cos(end_angle + sign * np.pi / 2 - heading))
                cost = radius * rotation + length - distances[index] + 0.75 * abs(angular_error)
                if cost >= best_cost:
                    continue
                line = np.linspace(arc[-1], target, 2 + int(np.ceil(length / .035)))
                connector = np.concatenate((arc, line[1:-1]))
                if safe(connector):
                    best = np.concatenate((connector, path[index:]))
                    best_cost = cost
    return path if best is None else best


def endpoint_turn_seed(path, start, goal, safe):
    """Preserve the grid route interior and seed local turns for both boundary headings."""
    xy = np.asarray(path[:, :2], dtype=float)
    xy = resample_xy(xy, max(len(xy), 200))
    from_start = _start_turn(xy, start, safe)
    reverse = np.array([*goal[:2], goal[2] + np.pi])
    fitted = _start_turn(from_start[::-1], reverse, safe)[::-1]
    yield fitted


def fit_visible_spline(paths, start, goal, clearance, *, curvature_weights):
    """Optimize the same 22 free controls and four locked controls as Path MeanFlow."""
    basis = _spline_basis(200)
    audit_basis = _spline_basis(1001)
    b, d, dd, beta = basis
    chord = np.linalg.norm(goal[:2] - start[:2])
    if chord < 1e-6:
        return None
    directions = np.column_stack((np.cos([start[2], goal[2]]), np.sin([start[2], goal[2]])))
    controls = np.zeros((b.shape[1], 2))
    controls[FIXED] = [start[:2], start[:2] + chord / beta * directions[0],
                       goal[:2] - chord / beta * directions[1], goal[:2]]
    best = best_controls = None
    peak_best = np.inf
    laplacian = np.diff(np.eye(b.shape[1]), n=2, axis=0)
    # 200 collocation samples guide the optimizer. Every returned curve is then
    # checked independently on the denser curvature and clearance grid.
    free_b, free_d, free_dd = b[:, 2:-2], d[:, 2:-2], dd[:, 2:-2]

    for path in paths:
        reference = resample_xy(path, len(b)).astype(float)
        reference[[0, -1]] = [start[:2], goal[:2]]
        # Minimum-bending initialization keeps grid stair steps out of the seed.
        design = np.vstack((b, 0.8 * laplacian))
        target = np.vstack((reference, np.zeros((len(laplacian), 2))))
        controls[2:-2] = np.linalg.lstsq(
            design[:, 2:-2], target - design[:, FIXED] @ controls[FIXED], rcond=None,
        )[0]

        def objective(flat, weight):
            controls[2:-2] = flat.reshape(-1, 2)
            xy, first, second, speed_sq, cross, kappa = _geometry(controls, basis)
            speed_sq = np.maximum(speed_sq, 1e-12)
            fit = xy - reference
            smooth = laplacian @ controls
            values, slopes = clearance.sample(xy)
            deficit = np.maximum(np.array([[0.225], [0.06]]) - values, 0)
            excess = np.maximum(np.abs(kappa) - 1.52, 0)
            min_speed = chord * 0.22
            speed_short = np.maximum(min_speed - np.sqrt(speed_sq), 0)
            pos_grad = fit - 100 * np.einsum("fn,fnc->nc", deficit, slopes)
            active = weight * excess * np.sign(kappa)
            curvature_first, curvature_second = _curvature_partials(first, second, speed_sq, cross)
            first_grad = (active[:, None] * curvature_first
                          - 2 * (speed_short / np.sqrt(speed_sq))[:, None] * first)
            second_grad = active[:, None] * curvature_second
            grad = free_b.T @ pos_grad + free_d.T @ first_grad + free_dd.T @ second_grad
            grad += 0.7 * laplacian[:, 2:-2].T @ smooth
            cost = (np.sum(fit ** 2) + 0.7 * np.sum(smooth ** 2)
                    + 100 * np.sum(deficit ** 2) + weight * np.sum(excess ** 2)
                    + 2 * np.sum(speed_short ** 2))
            return cost / (2 * len(b)), grad.ravel() / len(b)

        def keep(flat):
            nonlocal best, best_controls, peak_best
            controls[2:-2] = flat.reshape(-1, 2)
            xy, _, _, speed_sq, _, audited = _geometry(controls, audit_basis)
            peak = np.max(np.abs(audited))
            if (not np.isfinite(peak) or peak >= peak_best or np.min(speed_sq) < 1e-8
                    or not clearance.safe(xy)):
                return
            xy, first, _, _, _, curvature = _geometry(controls, basis)
            if not clearance.safe(_segment_thirds(xy)):
                return
            yaw = np.arctan2(first[:, 1], first[:, 0])
            best = dict(path=np.column_stack((xy, yaw)), curvature=curvature,
                        curvature_audit=audited, endpoint_tangent_yaw=yaw[[0, -1]])
            best_controls = controls.copy()
            peak_best = peak

        initial = controls[2:-2].ravel().copy()
        keep(initial)
        for weight in curvature_weights:
            if peak_best <= CURVATURE_LIMIT:
                return best
            solved = minimize(objective, initial, args=(weight,), jac=True, method="L-BFGS-B",
                              callback=keep, options={"maxiter": 125, "ftol": 5e-9, "maxls": 25})
            initial = solved.x
            keep(initial)
    if peak_best > CURVATURE_LIMIT:
        seed = best_controls if best_controls is not None else controls
        keep(_constrained_refinement(seed, basis, clearance, chord))
    return best


def postprocess_path(task, raw, *, seeds, curvature_weights=(0.35, 3.0, 24.0),
                     fallback_to_raw=False):
    """Fit and validate using only the planner's view, with a safe raw fallback."""
    started = perf_counter()
    output = dict(raw)
    if raw["found"]:
        visible = VisibleClearance(task.visible_obstacle_mask, task.mask)
        path = raw["path"]
        candidates = [*seeds(path, visible.safe), path]
        fitted = fit_visible_spline(candidates, task.start, task.goal, visible,
                                    curvature_weights=curvature_weights)
        if fitted is not None:
            output.update(fitted, postprocess_status="curvature_bounded" if
                          np.max(np.abs(fitted["curvature_audit"])) <= CURVATURE_LIMIT else "visible_safe_fit")
        elif fallback_to_raw and visible.safe(resample_xy(path, 1001)):
            output["postprocess_status"] = "safe_raw_fallback"
        else:
            output.update(found=False, path=None, failure_reason="no_visible_safe_fit",
                          postprocess_status="rejected")
    elapsed = (perf_counter() - started) * 1000
    return dict(output, raw_query_time_ms=raw["query_time_ms"], smooth_time_ms=elapsed,
                query_time_ms=raw["query_time_ms"] + elapsed)
