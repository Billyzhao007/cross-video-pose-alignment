"""对齐模型：双 LSTM、TCN、Transformer encoder。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class DualLSTMAlignment(nn.Module):
    """原 VideoGYM 双 LSTM 对齐模型（基线）。"""

    def __init__(
        self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.ref_encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.actual_encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, actual_features: torch.Tensor, ref_features: torch.Tensor) -> torch.Tensor:
        actual_out, _ = self.actual_encoder(actual_features)
        ref_out, _ = self.ref_encoder(ref_features)
        fused = self.fusion(torch.cat([actual_out, ref_out], dim=-1))
        return torch.sigmoid(self.output(fused)).squeeze(-1)


class TemporalBlock(nn.Module):
    """因果膨胀卷积块。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.padding = padding

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding == 0:
            return x
        return x[:, :, : -self.padding].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._chomp(self.conv1(x))
        out = self.dropout(self.relu(out))
        out = self._chomp(self.conv2(out))
        out = self.dropout(self.relu(out))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNAlignment(nn.Module):
    """时间卷积网络对齐：共享 TCN 编码 actual/ref 后逐帧融合。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        levels: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(levels):
            in_ch = input_dim if i == 0 else hidden_dim
            layers.append(
                TemporalBlock(
                    in_ch, hidden_dim, kernel_size, dilation=2**i, dropout=dropout
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim, 1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) → (B, D, T)
        h = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        return h

    def forward(self, actual_features: torch.Tensor, ref_features: torch.Tensor) -> torch.Tensor:
        a = self._encode(actual_features)
        r = self._encode(ref_features)
        # ref 全局池化后广播，避免长度错位时强制逐帧对齐编码
        r_pool = r.mean(dim=1, keepdim=True).expand_as(a)
        fused = self.fusion(torch.cat([a, r_pool], dim=-1))
        return torch.sigmoid(self.output(fused)).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerAlignment(nn.Module):
    """Transformer encoder 对齐模型。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
        max_len: int = 1024,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos = PositionalEncoding(hidden_dim, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim, 1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos(self.input_proj(x))
        return self.encoder(h)

    def forward(self, actual_features: torch.Tensor, ref_features: torch.Tensor) -> torch.Tensor:
        a = self._encode(actual_features)
        r = self._encode(ref_features)
        r_pool = r.mean(dim=1, keepdim=True).expand_as(a)
        fused = self.fusion(torch.cat([a, r_pool], dim=-1))
        return torch.sigmoid(self.output(fused)).squeeze(-1)


def build_model(name: str, input_dim: int, **kwargs) -> nn.Module:
    name = name.lower()
    if name in {"lstm", "dual_lstm", "dual-lstm"}:
        return DualLSTMAlignment(input_dim, **kwargs)
    if name == "tcn":
        return TCNAlignment(input_dim, **kwargs)
    if name in {"transformer", "tf"}:
        return TransformerAlignment(input_dim, **kwargs)
    raise ValueError(f"未知模型: {name}")
