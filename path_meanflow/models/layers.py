"""Attention, spatial encoding, and time conditioning for Path MeanFlow."""

import math

import numpy as np
import torch
from torch import nn


class TimestepEmbedder(nn.Module):
    """
    时间步嵌入模块（用正弦位置编码）
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        创建正弦时间步嵌入
        Args:
            t: (N,) 时间步张量
            dim: 输出维度
        """
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        Args:
            t: (N,) 时间步
        Returns:
            (N, hidden_size) 时间步嵌入
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class TrajDiTBlock(nn.Module):
    """
    路径规划专用DiT Block，支持Cross-Attention
    结构:
        Input (Path Tokens)
            |
        AdaLN (Time, Start, Goal) -> Norm
            |
        Self-Attention (路径点之间的平滑性/几何关系)
            |
        AdaLN -> Norm
            |
        Cross-Attention (路径点 查询 地图特征 -> 避障)
            |
        AdaLN -> Norm
            |
        Feed Forward
            |
        Output
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.n_heads = n_heads
            self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
            self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
            self.regime_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
            self.ffn = nn.Sequential(
                    nn.Linear(d_model, d_ff),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_ff, d_model),
                    nn.Dropout(dropout)
            )
            self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(d_model, 9 * d_model, bias=True)
            )
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, regime_feat, c):
            params = self.adaLN_modulation(c).chunk(9, dim=-1)
            (shift_msa, scale_msa, gate_msa,
                shift_mca, scale_mca, gate_mca,
                shift_mlp, scale_mlp, gate_mlp) = params
            # 1. Self-Attention
            x_norm = self.norm1(x)
            x_norm = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
            attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, need_weights=False)
            x = x + gate_msa.unsqueeze(1) * attn_out
            # 2. Cross-Attention
            x_norm = self.norm2(x)
            x_norm = x_norm * (1 + scale_mca.unsqueeze(1)) + shift_mca.unsqueeze(1)
            attn_out, _ = self.regime_cross_attn(x_norm, regime_feat, regime_feat, need_weights=False)
            x = x + gate_mca.unsqueeze(1) * attn_out
            # 3. FFN
            x_norm = self.norm3(x)
            x_norm = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
            ffn_out = self.ffn(x_norm)
            x = x + gate_mlp.unsqueeze(1) * ffn_out
            return x


class MultiScalePositionalEncoding(nn.Module):
    """
    动态2D位置编码：支持任意(H, W)的特征图。
    用于多尺度KV场景（如25x25与12x12并存）。
    """
    def __init__(self, d_hid):
        super().__init__()
        self.d_hid = d_hid

    def _build_2d_sincos(self, h, w, device, dtype):
        # 2D sin-cos，优先按4路拆分；若d_hid非4倍数，尾部补零
        d_quarter = self.d_hid // 4
        d_used = d_quarter * 4

        y = torch.arange(h, device=device, dtype=dtype)
        x = torch.arange(w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        yy = yy.reshape(-1, 1)
        xx = xx.reshape(-1, 1)

        if d_quarter > 0:
            div_term = torch.exp(
                torch.arange(d_quarter, device=device, dtype=dtype) *
                (-math.log(10000.0) / max(d_quarter, 1))
            ).unsqueeze(0)  # (1, d_quarter)

            pos_x = xx * div_term
            pos_y = yy * div_term

            pe = torch.cat([
                torch.sin(pos_x), torch.cos(pos_x),
                torch.sin(pos_y), torch.cos(pos_y)
            ], dim=1)  # (H*W, 4*d_quarter)
        else:
            pe = torch.zeros((h * w, 0), device=device, dtype=dtype)

        if d_used < self.d_hid:
            pad = torch.zeros((h * w, self.d_hid - d_used), device=device, dtype=dtype)
            pe = torch.cat([pe, pad], dim=1)

        return pe.unsqueeze(0)  # (1, H*W, D)

    def forward(self, x, conv_shape):
        if conv_shape is None:
            raise ValueError("MultiScalePositionalEncoding requires conv_shape=(H,W).")
        h, w = int(conv_shape[0]), int(conv_shape[1])
        pos = self._build_2d_sincos(h, w, x.device, x.dtype)
        if x.shape[1] != h * w:
            raise ValueError(f"Token length mismatch: got {x.shape[1]}, expected {h*w} for conv_shape={conv_shape}.")
        return x + pos


class ImplicitGuidanceEncoder(nn.Module):
    """
    生成与轨迹进度对齐的隐式 guidance tokens。

    guidance queries 由 start/goal SE(2)、t/h 和可学习进度 token 构成，
    再由这些非逐点噪声 query 去读取 normal map tokens。
    """
    def __init__(self, d_model, n_heads, d_ff, n_path_steps=25, dropout=0.1, n_self_layers=1):
        super().__init__()
        self.n_path_steps = n_path_steps

        self.start_embedder = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.goal_embedder = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.task_fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.time_fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.progress_embed = nn.Parameter(
            torch.randn(1, n_path_steps, d_model) * 0.02
        )
        self.query_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(2 * d_model, 2 * d_model)
        )

        self.map_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.query_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.map_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.guidance_self_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            for _ in range(n_self_layers)
        ])
        self.output_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, map_tokens, start_pose, goal_pose, t_emb, h_emb):
        B = map_tokens.shape[0]

        start_token = self.start_embedder(start_pose)
        goal_token = self.goal_embedder(goal_pose)
        task_context = self.task_fusion(torch.cat([start_token, goal_token], dim=-1))
        time_context = self.time_fusion(torch.cat([t_emb, h_emb], dim=-1))

        context = torch.cat([task_context, time_context], dim=-1)
        shift, scale = self.query_film(context).chunk(2, dim=-1)

        queries = self.progress_embed.expand(B, -1, -1)
        queries = queries * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        q = self.query_norm(queries)
        kv = self.map_norm(map_tokens)
        guidance, _ = self.map_attn(q, kv, kv, need_weights=False)
        guidance = queries + guidance

        for layer in self.guidance_self_layers:
            guidance = layer(guidance)

        return self.output_norm(guidance)
