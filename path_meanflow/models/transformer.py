"""Single-step terrain-conditional Path MeanFlow Transformer."""

import torch
import torch.utils.checkpoint
from einops.layers.torch import Rearrange
from torch import nn

from path_meanflow.config import CANONICAL_MAP_CONFIG
from path_meanflow.geometry.boundary_path import BoundaryConstrainedPathRepresentation
from .layers import ImplicitGuidanceEncoder, MultiScalePositionalEncoding, TimestepEmbedder, TrajDiTBlock
from .terrain_encoder import RouteLocationConditioner, TerrainLocationDecoder


class PathMeanFlowTransformer(nn.Module):
    """Predict the free coordinates of a boundary-constrained B-spline."""

    NUM_EDGES = 22
    NUM_CONTROL_POINTS = 26

    def __init__(
        self,
        n_layers=6,
        n_heads=8,
        d_model=512,
        d_inner=1024,
        dropout=0.1,
        coordinate_scale=CANONICAL_MAP_CONFIG.half_extent,
        map_channels=4,
        map_norm='batch',
        trajectory_decoder=None,
        location_conditioning=False,
        location_raw_map=False,
    ):
        super().__init__()
        self.coordinate_scale = float(coordinate_scale)
        self.map_channels = int(map_channels)
        if map_norm not in ('batch', 'group'):
            raise ValueError("map_norm must be 'batch' or 'group'")

        def normalization(channels):
            if map_norm == 'batch':
                return nn.BatchNorm2d(channels)
            groups = next(g for g in range(min(8, channels), 0, -1) if channels % g == 0)
            return nn.GroupNorm(groups, channels)

        self.use_gradient_checkpoint = True

        self.map_fe_block1 = nn.Sequential(
            nn.Conv2d(self.map_channels, d_model//8, kernel_size=3, padding=1),
            normalization(d_model//8),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.map_fe_block2 = nn.Sequential(
            nn.Conv2d(d_model//8, d_model//4, kernel_size=3, padding=1),
            normalization(d_model//4),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.map_fe_block3 = nn.Sequential(
            nn.Conv2d(d_model//4, d_model//2, kernel_size=3, padding=1),
            normalization(d_model//2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.map_fe_block4 = nn.Sequential(
            nn.Conv2d(d_model//2, d_model, kernel_size=3, padding=1),
            normalization(d_model),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            normalization(d_model),
            nn.ReLU(),
        )

        self.reorder_dims = Rearrange('b c h w -> b (h w) c')
        self.map_position_enc = MultiScalePositionalEncoding(d_model)
        self.dropout = nn.Dropout(p=dropout)

        self.guidance_encoder = ImplicitGuidanceEncoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_inner,
            n_path_steps=self.NUM_EDGES,
            dropout=dropout,
            n_self_layers=1
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 5),  # 4 = time + time_h + start + goal
            nn.GELU(),
            nn.Linear(d_model * 5, d_model)
        )

        self.pose_embedder = nn.Sequential(
            nn.Linear(4, d_model),  # (x,y,cos(θ),sin(θ)) - 4维角度编码
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

        self.path_patchify = nn.Sequential(
            nn.Linear(2, d_model // 2),  # 2维输入: (x,y) 控制点
            nn.GELU(),
            nn.Linear(d_model // 2, d_model)
        )
        self.path_pos_embed = nn.Parameter(
            torch.randn(1, self.NUM_EDGES, d_model) * 0.02
        )

        self.time_embedder = TimestepEmbedder(d_model)

        self.dit_blocks = nn.ModuleList([
            TrajDiTBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_inner,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

        self.main_pred = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # (x, y)
        )
        self.num_edges = self.NUM_EDGES
        self.num_control_points = self.NUM_CONTROL_POINTS
        self.trajectory_representation = (
            BoundaryConstrainedPathRepresentation()
        )

        self.register_buffer('t_sample_mean', torch.tensor(-0.8))  # logit空间的均值
        self.register_buffer('t_sample_std', torch.tensor(0.8))   # logit空间的标准差
        self.terrain_decoder = None
        self.location_conditioner = None
        if location_conditioning:
            width = self.layer_norm.normalized_shape[0]
            self.location_conditioner = RouteLocationConditioner(
                width // 4, width, raw_map_channels=self.map_channels if location_raw_map else 0)
        if trajectory_decoder is not None:
            if trajectory_decoder not in ("terrain_location_ends", "terrain_location_calibrated", "joint_ends"):
                raise ValueError(f"Unknown trajectory decoder {trajectory_decoder!r}")
            if self.map_channels != 4 or self.coordinate_scale != 12.0:
                raise ValueError("The forest location decoder requires the canonical 24 m, four-channel input")
            self.terrain_decoder = TerrainLocationDecoder(
                calibrated_location=trajectory_decoder == "terrain_location_calibrated",
                joint_ends=trajectory_decoder == "joint_ends")


    def validate_path_coordinates(self, path_coordinates):
        """Validate 44-D free path coordinates; no projection is required."""
        if path_coordinates.ndim != 3 or path_coordinates.shape[1:] != (
            self.num_edges,
            2,
        ):
            raise ValueError(
                f"Expected state (B,{self.num_edges},2), got "
                f"{tuple(path_coordinates.shape)}"
            )
        return path_coordinates

    @staticmethod
    def _condition_pose_to_xy_yaw(condition_pose):
        """Convert normalized ``(x,y,cos,sin)`` model conditions to poses."""
        if condition_pose.ndim != 2 or condition_pose.shape[1] != 4:
            raise ValueError(
                "condition_pose must have shape (B,4), got "
                f"{tuple(condition_pose.shape)}"
            )
        yaw = torch.atan2(condition_pose[:, 3], condition_pose[:, 2])
        return torch.cat([condition_pose[:, :2], yaw[:, None]], dim=1)

    def decode_path_coordinates(
        self,
        path_coordinates,
        start_pose,
        goal_pose,
    ):
        """Decode 44-D free path coordinates to B-spline control points."""
        path_coordinates = self.validate_path_coordinates(path_coordinates)
        return self.trajectory_representation.decode_control_points(
            path_coordinates,
            self._condition_pose_to_xy_yaw(start_pose),
            self._condition_pose_to_xy_yaw(goal_pose),
        )

    def evaluate_trajectory_state(self, state, start_pose, goal_pose):
        """Return physical p, p', p'', yaw and curvature analytically."""
        state = self.validate_path_coordinates(state)
        geometry = self.trajectory_representation.evaluate(
            state,
            self._condition_pose_to_xy_yaw(start_pose),
            self._condition_pose_to_xy_yaw(goal_pose),
        )
        scale = float(self.coordinate_scale)
        for key in (
            "control_points",
            "position",
            "first_derivative",
            "second_derivative",
            "speed",
        ):
            geometry[key] = geometry[key] * scale
        geometry["curvature"] = geometry["curvature"] / scale
        return geometry

    def curvature_training_derivatives(self, control_points, num_points):
        """Sample the curvature loss grid from decoded controls in meters."""
        return self.trajectory_representation.derivatives_on_grid(control_points, num_points)

    def audit_trajectory_state_curvature(self, state, start_pose, goal_pose):
        """Return physical curvature on the representation's 1001-point grid."""
        state = self.validate_path_coordinates(state)
        curvature = self.trajectory_representation.audit_curvature(
            state,
            self._condition_pose_to_xy_yaw(start_pose),
            self._condition_pose_to_xy_yaw(goal_pose),
        )
        return curvature / float(self.coordinate_scale)

    def forward(
        self,
        map_input,
        noisy_path,
        timestep,
        timestep_r,
        start_pose,
        goal_pose,
        return_features=False,
        *,
        route_only=False,
    ):
        """
        由带噪路径、地图和起终位姿预测目标路径的自由坐标。

        引导编码器先用 22 个路径进度查询读取空间地图特征。每层 DiT 的
        路径 token 随后读取这 22 个引导向量。时间 t、区间长度 t-r 和
        起终位姿通过 AdaLN 调制各层。

        Args:
            map_input: (B, 4, H, W)，前三通道为法向量/遮挡高斯噪声，
                第四通道为 1=允许进入、0=禁止进入的统一 mask。
            noisy_path: (B,22,2) 加噪后的自由路径坐标
            timestep: (B,) 连续时间步 t ∈ [0, 1]
                     t=0: 纯数据, t=1: 纯噪声
            timestep_r: (B,) MeanFlow 区间下界 r
            start_pose: (B, 4) 起点坐标 (x,y,cos(θ),sin(θ)) - 已归一化
            goal_pose: (B, 4) 终点坐标 (x,y,cos(θ),sin(θ)) - 已归一化

        Returns:
            model_output: (B,22,2) 自由路径坐标预测
        """
        B = map_input.shape[0]
        if map_input.ndim != 4 or map_input.shape[1] != self.map_channels:
            raise ValueError(
                f"Expected map_input (B,{self.map_channels},H,W), got "
                f"{tuple(map_input.shape)}"
            )

        feat_50 = self.map_fe_block1(map_input)
        feat_25 = self.map_fe_block2(feat_50)
        feat_12 = self.map_fe_block3(feat_25)
        feat_12 = self.map_fe_block4(feat_12)

        map_tokens = self.reorder_dims(feat_12)
        map_tokens = self.map_position_enc(map_tokens, conv_shape=feat_12.shape[-2:])

        if noisy_path.ndim != 3 or noisy_path.shape[1:] != (self.num_edges, 2):
            raise ValueError(
                f"Expected noisy_path (B,{self.num_edges},2), "
                f"got {tuple(noisy_path.shape)}"
            )

        path_tokens = self.path_patchify(noisy_path)  # (B, 22, D)
        combined_tokens = path_tokens + self.path_pos_embed

        combined_tokens = self.layer_norm(combined_tokens)
        combined_tokens = self.dropout(combined_tokens)

        t_emb = self.time_embedder(timestep)      # (B, D) - 时间步
        h_emb = self.time_embedder(torch.clamp(timestep - timestep_r, min=0.0, max=1.0))  # (B, D) - pMF步长
        s_emb = self.pose_embedder(start_pose)    # (B, D) - 起点
        g_emb = self.pose_embedder(goal_pose)     # (B, D) - 终点

        cond = self.cond_mlp(torch.cat([t_emb, h_emb, s_emb, g_emb], dim=-1))

        guidance_tokens = self.guidance_encoder(
            map_tokens=map_tokens,
            start_pose=start_pose,
            goal_pose=goal_pose,
            t_emb=t_emb,
            h_emb=h_emb
        )

        location_logits = None
        if getattr(self, "location_conditioner", None) is not None:
            location_tokens, location_logits = self.location_conditioner(
                feat_25, start_pose, goal_pose, guidance_tokens.size(1), raw_map=map_input)
            guidance_tokens = guidance_tokens + location_tokens

        x = combined_tokens
        for block in self.dit_blocks:
            if self.training and self.use_gradient_checkpoint:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, guidance_tokens, cond, use_reentrant=False
                )
            else:
                x = block(x, guidance_tokens, cond)

        x = self.layer_norm(x)  # 最后LayerNorm

        raw_v = self.main_pred(x)
        state = self.validate_path_coordinates(raw_v)
        if self.terrain_decoder is not None and not route_only:
            state = self.terrain_decoder(self, state, map_input, timestep, start_pose, goal_pose)
        if return_features:
            return state, {
                "path_tokens": x,
                "guidance_tokens": guidance_tokens,
                "map_tokens": map_tokens,
                **({"location_logits": location_logits} if location_logits is not None else {}),
            }
        return state

    def sample_one_step(
        self,
        map_input,
        start_pose,
        goal_pose,
        source_noise=None,
        return_state=False,
    ):
        """Sample the one-step map from source noise to path coordinates."""
        device = map_input.device
        B = map_input.shape[0]

        if source_noise is None:
            source_noise = torch.randn(
                B, self.num_edges, 2, device=device, dtype=map_input.dtype
            )
        else:
            source_noise = torch.as_tensor(
                source_noise, device=device, dtype=map_input.dtype
            )
            if source_noise.shape != (B, self.num_edges, 2):
                raise ValueError(
                    f"Expected source_noise {(B, self.num_edges, 2)}, got "
                    f"{tuple(source_noise.shape)}"
                )
        z = self.validate_path_coordinates(source_noise)

        t_batch = torch.ones(B, device=device)
        r_batch = torch.zeros(B, device=device) # 目标是 0

        pred_x0 = self.forward(map_input, z, t_batch, r_batch, start_pose, goal_pose)
        pred_x0 = self.validate_path_coordinates(pred_x0)
        if return_state:
            return pred_x0
        return self.decode_path_coordinates(pred_x0, start_pose, goal_pose)
