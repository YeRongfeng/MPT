"""Forest trajectory decoder trained to locate a demonstrated path in map coordinates."""
import math

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn
from torch.nn import functional as F


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _tangent_frame(direction):
    tangent = F.normalize(direction, dim=-1)
    normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=-1)
    return torch.stack((tangent, normal), dim=-1)


def _map_samples(image, grid):
    """Bilinear interpolation with zero padding and forward-mode AD for MeanFlow."""
    height, width = image.shape[-2:]
    x = ((grid[..., 0] + 1) * width - 1) / 2
    y = ((grid[..., 1] + 1) * height - 1) / 2
    col, row = x.floor().long(), y.floor().long()
    fx, fy = (x - col)[:, None], (y - row)[:, None]
    pixels = image.flatten(2)

    def sample(cx, cy):
        valid = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
        address = (cy.clamp(0, height - 1) * width + cx.clamp(0, width - 1)).flatten(1)
        values = pixels.gather(2, address[:, None].expand(-1, image.size(1), -1))
        return values.reshape(*image.shape[:2], *x.shape[1:]) * valid[:, None]

    return ((sample(col, row) * (1 - fx) + sample(col + 1, row) * fx) * (1 - fy)
            + (sample(col, row + 1) * (1 - fx) + sample(col + 1, row + 1) * fx) * fy)


class RouteLocationConditioner(nn.Module):
    """Read the lateral distribution for each route station before the DiT predicts coordinates."""
    def __init__(self, channels, width, raw_map_channels: int = 0):
        super().__init__()
        self.raw_map_channels = raw_map_channels
        u = np.linspace(0, 1, 48)
        spline = BSpline(np.r_[np.zeros(3), np.linspace(0, 1, 24), np.ones(3)], np.eye(26), 3)
        self.register_buffer("basis", torch.tensor(spline(u), dtype=torch.float32))
        self.register_buffer("progress", torch.tensor(u, dtype=torch.float32))
        self.register_buffer("lateral", (torch.arange(60) + .5) / 30 - 1)
        self.map_projection = nn.Conv2d(channels, 24, 1)
        self.pose_projection = nn.Linear(8, 24)
        self.classifier = nn.Sequential(
            nn.Conv2d(26 + raw_map_channels, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=3, padding=3), nn.SiLU(),
            nn.Conv2d(24, 1, 1))
        self.distribution_embedding = nn.Linear(60, width, bias=False)

    def forward(self, features, start, goal, token_count, raw_map=None):
        # In the canonical frame the chord lies on the x axis. The label and
        # query share the same spline parameter; the label uses the expert y.
        x = start[:, :1] + (goal[:, :1] - start[:, :1]) * self.progress
        x, y = torch.broadcast_tensors(x[:, None], self.lateral[None, :, None])
        grid = torch.stack((x, y), dim=-1)
        observed = _map_samples(self.map_projection(features), grid)
        pose = self.pose_projection(torch.cat((start, goal), dim=1))[:, :, None, None]
        inputs = [observed + pose, x[:, None], y[:, None]]
        if self.raw_map_channels:
            if raw_map is None or raw_map.size(1) != self.raw_map_channels:
                raise ValueError(f"Location conditioning requires {self.raw_map_channels} raw map channels")
            inputs.append(_map_samples(raw_map, grid))
        logits = self.classifier(torch.cat(inputs, dim=1))[:, 0]
        probability = logits.softmax(dim=1)
        # Retain all 60 bins, including distinct left and right modes.
        stations = F.interpolate(probability, size=token_count, mode="linear", align_corners=True)
        tokens = self.distribution_embedding(stations.transpose(1, 2) * math.sqrt(60))
        return tokens, logits

    def expert_loss(self, logits, normalized_controls):
        y = (self.basis @ normalized_controls)[:, :, 1]
        index = ((y - self.lateral[0]) * 30).clamp(0, 59)
        left = index.floor().long()
        right = (left + 1).clamp(max=59)
        w = index - left
        logp = logits.log_softmax(1)
        return -((1-w) * logp.gather(1, left[:, None])[:, 0]
                 + w * logp.gather(1, right[:, None])[:, 0]).mean()


class TerrainLocationHead(nn.Module):
    def __init__(self, spline):
        super().__init__()
        basis = spline(np.linspace(0, 1, 48))
        u = np.clip((np.arange(26) - 3) / 19, 0, 1)
        modes = np.sin(np.pi * u[:, None]) ** 2 * np.stack(((1-u)**2, 2*u*(1-u), u**2), axis=1)
        modes[:4] = modes[-4:] = 0
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))
        self.register_buffer("fit_shift", torch.tensor(modes @ np.linalg.pinv(basis @ modes), dtype=torch.float32))
        self.register_buffer("rows", torch.arange(60) * 0.4 - 11.8)
        self.register_buffer("scale", torch.ones(()))
        layers = []
        channels = 5
        for dilation in (1, 2, 4, 8, 1):
            layers.extend((nn.Conv2d(channels, 16, 3, padding=dilation, dilation=dilation),
                           nn.GroupNorm(4, 16), nn.SiLU()))
            channels = 16
        self.score = nn.Sequential(*layers, nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def location_logits(self, image, controls):
        xy = self.basis @ controls
        x, y = torch.broadcast_tensors(xy[:, None, :, 0], self.rows[None, :, None])
        observed = _map_samples(image, torch.stack((x, y), dim=-1) / 12)
        distance = (y - xy[:, None, :, 1]) / self.scale
        prior = -0.5 * distance.square()
        logits = self.score(torch.cat((observed, distance[:, None]), dim=1))[:, 0] + prior
        return logits, prior

    def forward(self, image, controls):
        logits, prior = self.location_logits(image, controls)
        offset = ((logits.softmax(1) - prior.softmax(1)) * self.rows[None, :, None]).sum(1)
        shift = offset @ self.fit_shift.T
        return controls + torch.stack((torch.zeros_like(shift), shift), dim=-1)



class CalibratedLocationHead(TerrainLocationHead):
    """Adapt lateral motion along a visible, traversable backbone path."""
    def __init__(self, spline):
        super().__init__(spline)
        from path_meanflow.config import SAFETY_COST_CONFIG as cfg

        u = np.linspace(0, 1, 257)
        self.register_buffer("route_position", torch.tensor(spline(u), dtype=torch.float32))
        self.register_buffer("route_velocity", torch.tensor(spline(u, 1), dtype=torch.float32))
        self.register_buffer("support", torch.tensor(
            [cfg.stability_h_meters, cfg.stability_a_meters, cfg.stability_b_meters]))
        layers = []
        for channels, dilation in ((12, 1), (24, 2), (24, 4), (24, 8)):
            layers.extend((nn.Conv1d(channels, 24, 3, padding=dilation, dilation=dilation), nn.SiLU()))
        self.read_gain = nn.Sequential(*layers, nn.Conv1d(24, 1, 1))
        nn.init.zeros_(self.read_gain[-1].weight)
        nn.init.zeros_(self.read_gain[-1].bias)

    def route_is_visible_and_stable(self, image, controls):
        xy = self.route_position @ controls
        tangent = F.normalize(self.route_velocity @ controls, dim=-1)
        height, width = image.shape[-2:]
        col = (((xy[:, :, 0] / 12 + 1) * width - 1) / 2).floor().long()
        row = (((xy[:, :, 1] / 12 + 1) * height - 1) / 2).floor().long()
        # Check each neighboring canonical cell. Averaging opposing slopes can hide steep terrain.
        ix = torch.stack((col, col+1, col, col+1), dim=2)
        iy = torch.stack((row, row, row+1, row+1), dim=2)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        address = (iy.clamp(0, height-1) * width + ix.clamp(0, width-1)).flatten(1)
        cells = image.flatten(2).gather(2, address[:, None].expand(-1, 4, -1))
        nx, ny, nz, known = cells.reshape(image.size(0), 4, xy.size(1), 4).unbind(1)
        along = nx * tangent[:, :, 0, None] + ny * tangent[:, :, 1, None]
        across = -nx * tangent[:, :, 1, None] + ny * tangent[:, :, 0, None]
        norm = (nx.square() + ny.square() + nz.square()).sqrt().clamp_min(1e-12)
        across = across * nz.abs() / norm
        h, edge_y, edge_x = self.support.unbind()
        shift = h * torch.hypot(nx, ny) / nz.abs().clamp_min(1e-12)
        denom = torch.hypot(along, across).clamp_min(1e-12)
        safe = ((shift * along.abs() < edge_x * denom)
                & (shift * across.abs() < edge_y * denom))
        return (inside & (known > .5) & (nz.abs() > 1e-6) & safe).all(2).all(1)

    def forward(self, image, controls):
        logits, prior = self.location_logits(image, controls)
        prob = logits.softmax(1)
        rows = self.rows[None, :, None]
        raw = ((prob - prior.softmax(1)) * rows).sum(1)
        base = self.basis @ controls
        displacement = raw @ self.fit_shift.T @ self.basis.T
        routed = base + torch.stack((torch.zeros_like(raw), displacement), dim=-1)
        features = []
        for xy in (base, routed):
            nx, ny, nz, visible = _map_samples(image, xy[:, None] / 12).squeeze(2).unbind(1)
            tangent = F.normalize(F.pad(xy[:, 2:] - xy[:, :-2], (0, 0, 1, 1), mode="replicate"), dim=-1)
            along = nx * tangent[:, :, 0] + ny * tangent[:, :, 1]
            across = ny * tangent[:, :, 0] - nx * tangent[:, :, 1]
            features.extend((along * visible, across * visible, nz * visible, visible))
        mean = (prob * rows).sum(1, keepdim=True)
        spread = (prob * (rows-mean).square()).sum(1).clamp_min(1e-8).sqrt()
        phase = torch.linspace(-1, 1, raw.size(1), device=raw.device).expand_as(raw)
        features.extend((raw, spread, (routed-base)[:, :, 1], phase))
        gain = 2 * self.read_gain(torch.stack(features, dim=1))[:, 0].sigmoid()
        enabled = self.route_is_visible_and_stable(image, controls)[:, None]
        shift = torch.where(enabled, gain * raw, raw) @ self.fit_shift.T
        return controls + torch.stack((torch.zeros_like(shift), shift), dim=-1)


class SplineEndGeometry(nn.Module):
    """Regress changes to the three free controls closest to each endpoint."""
    def __init__(self, spline):
        super().__init__()
        phase = np.linspace(0, 5 / 23, 81)
        self.register_buffer("velocity", torch.tensor(spline(phase, 1)[:, :8] / 23, dtype=torch.float32))
        self.register_buffer("acceleration", torch.tensor(spline(phase, 2)[:, :8] / 23**2, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(33, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 6))

    def forward(self, controls):
        ends = torch.cat((controls[:, :8], controls.flip(1)[:, :8]))
        local = ends - ends[:, :1]
        frame = _tangent_frame(local[:, 1])
        points = local @ frame
        velocity = self.velocity @ points
        curvature = _cross(velocity, self.acceleration @ points) / velocity.norm(dim=-1).clamp_min(.005)**3
        features = torch.cat((points.flatten(1), torch.asinh(curvature[:, ::5] / 1.6)), dim=1)
        delta = self.net(features).reshape(-1, 3, 2) * (curvature.abs().amax(1) > 1.6)[:, None, None]
        left, right = (delta @ frame.transpose(1, 2)).chunk(2)
        return torch.cat((controls[:, :2], controls[:, 2:5] + left, controls[:, 5:21],
                          controls[:, 21:24] + right.flip(1), controls[:, 24:]), dim=1)


class CurvatureBoundedEnds(nn.Module):
    """Interpolate boundary handles under the 1.6/m limit used to train this decoder."""
    def __init__(self, spline):
        super().__init__()
        phase = np.linspace(0, 8 / 23, 97)
        self.register_buffer("position", torch.tensor(spline(phase)[:, :11], dtype=torch.float32), persistent=False)
        self.register_buffer("vel", torch.tensor(spline(phase, 1)[:, :11] / 23, dtype=torch.float32))
        self.register_buffer("acc", torch.tensor(spline(phase, 2)[:, :11] / 23**2, dtype=torch.float32))
        grid = torch.linspace(0, 1, 33)
        self.register_buffer("quad", torch.stack(((1-grid)**2, 2*grid*(1-grid), grid**2), dim=1))
        self.register_buffer("dquad", torch.stack((-2*(1-grid), 2-4*grid, 2*grid), dim=1))
        self.adjust = nn.Sequential(nn.Linear(43, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 12))

    @staticmethod
    def _bernstein(values):
        left, middle, right = values[:, :-2:2], values[:, 1::2], values[:, 2::2]
        return torch.stack((left, 2 * middle - (left + right) * .5, right), dim=2)

    def signed_curvature(self, points):
        velocity = self.vel @ points
        return _cross(velocity, self.acc @ points) / velocity.norm(dim=-1).clamp_min(.001)**3

    def adjacent_curvature_loss(self, controls):
        """Curvature part of the forest end refit, now on the final one-step prediction (metres)."""
        ends = torch.cat((controls[:, :11], controls.flip(1)[:, :11]))
        curvature = self.signed_curvature(ends - ends[:, :1]).abs()[:, 13:]
        # Samples 0..12 cover the analytically bounded first span. The 1.48/m
        # training margin and these two reductions are from fit_routed_ends.
        violation = torch.relu(torch.log(curvature.clamp_min(.1) / 1.48))
        return violation.amax(dim=1).mean() + violation.mean()

    def displacement_loss(self, before, after):
        delta = after - before
        ends = torch.cat((delta[:, :11], delta.flip(1)[:, :11]))
        return ((self.position @ ends) / .2).square().mean()

    def boundary_handles(self, points):
        # The velocity on the first cubic span is a quadratic Bezier curve.
        limit = 1.6 - .0005
        p0, p1, p2, p3 = points[:, :4].unbind(1)
        first_velocity, middle_velocity, last_velocity = 3*(p1-p0), 1.5*(p2-p1), .5*p3 + .25*p2 - .75*p1
        handles = torch.stack((first_velocity, middle_velocity, last_velocity), dim=1)
        velocity, acceleration = self.quad @ handles, self.dquad @ handles
        velocity_bounds = self._bernstein(velocity)
        numerator = self._bernstein(_cross(velocity, acceleration))
        tangent = F.normalize(velocity[:, 1::2], dim=-1)
        speed = (velocity_bounds * tangent[:, :, None]).sum(-1).amin(2)
        safe = ((speed > 0) & (numerator.abs().amax(2) <= limit * speed**3)).all(1)

        initial = F.normalize(first_velocity, dim=-1)[:, None]
        bisector = initial + tangent
        axis = torch.where(bisector.norm(dim=-1, keepdim=True) > .1, F.normalize(bisector, dim=-1), initial)
        m0 = (first_velocity[:, None] * axis).sum(-1)[:, :, None, None]
        m1 = (velocity_bounds * axis[:, :, None]).sum(-1).amin(2)[:, :, None, None]
        difference = m1 - m0
        n1 = torch.stack((-numerator, numerator), dim=-1)
        initial_numerator = self._bernstein(_cross(first_velocity[:, None], acceleration))
        n0 = torch.stack((-initial_numerator, initial_numerator), dim=-1)

        # Lower bound on the curvature margin along interpolation from the original tangent.
        f0, f1 = limit * m0**3, limit * m1**3 - n1
        cubic = limit * difference**3
        quadratic = 3 * limit * m0 * difference**2 - (n1 - n0)
        bound = torch.maximum(quadratic + cubic, quadratic + 2*cubic).clamp_min(0)
        linear = f1 - f0 - bound
        disc = linear.square() - 4*bound*f0
        root = 2*f0 / (-linear + disc.clamp_min(1e-24).sqrt()).clamp_min(1e-12)
        cap = torch.where((linear < 0) & (disc >= 0), root, torch.ones_like(root)).amin((1, 2, 3)).clamp(0, 1)
        minimum = (first_velocity.norm(dim=-1) * .01)[:, None, None, None]
        speed_cap = torch.where(m1 < minimum, (m0-minimum)/(m0-m1).clamp_min(1e-12), torch.ones_like(m1))
        cap = torch.minimum(cap, speed_cap.amin((1, 2, 3)).clamp(0, 1))[:, None]
        q2 = p1 + (first_velocity + cap*(middle_velocity-first_velocity)) / 1.5
        q3 = 2*(first_velocity + cap*(last_velocity-first_velocity)) + 1.5*p1 - .5*q2
        return torch.where(safe[:, None, None], points[:, 2:4], torch.stack((q2, q3), dim=1))

    def forward(self, controls):
        ends = torch.cat((controls[:, :11], controls.flip(1)[:, :11]))
        frame = _tangent_frame(ends[:, 1] - ends[:, 0])
        points = (ends - ends[:, :1]) @ frame
        curvature = self.signed_curvature(points)
        handles = self.boundary_handles(points)
        features = torch.cat((points.flatten(1), torch.asinh(curvature[:, ::6] / 1.6),
                              (handles - points[:, 2:4]).flatten(1)), dim=1)
        active = (curvature.abs().amax(1) > 1.6) | ((handles-points[:, 2:4]).abs().amax((1, 2)) > 1e-6)
        change = self.adjust(features).reshape(-1, 6, 2) * active[:, None, None]
        proposal = torch.cat((points[:, :2], points[:, 2:8] + change, points[:, 8:]), dim=1)
        moved = torch.cat((self.boundary_handles(proposal), proposal[:, 4:8]), dim=1)
        left, right = ((moved - points[:, 2:8]) @ frame.transpose(1, 2)).chunk(2)
        return torch.cat((controls[:, :2], controls[:, 2:8] + left, controls[:, 8:-8],
                          controls[:, -8:-2] + right.flip(1), controls[:, -2:]), dim=1)


class TerrainLocationDecoder(nn.Module):
    def __init__(self, calibrated_location=False, joint_ends=False):
        super().__init__()
        knots = np.r_[np.zeros(3), np.linspace(0, 1, 24), np.ones(3)]
        spline = BSpline(knots, np.eye(26), 3)
        self.location = None
        if not joint_ends:
            self.location = CalibratedLocationHead(spline) if calibrated_location else TerrainLocationHead(spline)
        self.geom = SplineEndGeometry(spline).requires_grad_(joint_ends)
        self.end = CurvatureBoundedEnds(spline).requires_grad_(joint_ends)
        if joint_ends:
            # Begin with the analytic endpoint rule. Both learned residuals
            # receive gradients on the first update without random metric offsets.
            for output in (self.geom.net[-1], self.end.adjust[-1]):
                nn.init.zeros_(output.weight)
                nn.init.zeros_(output.bias)

    def forward(self, model, state, image, time, start, goal):
        chord = goal[:, :2] - start[:, :2]
        frame = _tangent_frame(chord)
        distance = chord.norm(dim=-1) * model.coordinate_scale
        scale = ((time + 1e-5) / (1 + 1e-5))[:, None, None]
        inverse = model.trajectory_representation.source_factor_inverse

        def controls(s):
            return model.decode_path_coordinates(s, start, goal) * model.coordinate_scale

        def encode_delta(before, after):
            local = ((after - before)[:, 2:-2] @ frame) / distance[:, None, None]
            return scale * (inverse.to(local) @ local)

        original = controls(state)
        routed, curve = state, original
        if self.location is not None:
            routed = state + encode_delta(original, self.location(image, original))
            curve = controls(routed)
        return routed + encode_delta(curve, self.end(self.geom(curve)))
