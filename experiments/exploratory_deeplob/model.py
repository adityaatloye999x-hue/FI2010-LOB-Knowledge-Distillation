"""Configurable DeepLOB-style CNN-LSTM classifier (not an exact reproduction)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TeacherAConfig:
    cnn_channels: tuple[int, ...] = (32, 64)
    cnn_kernel_size: int = 3
    pooled_lob_levels: int = 5
    lstm_hidden_size: int = 128
    lstm_layers: int = 2
    dropout: float = 0.2
    num_classes: int = 3
    input_features: int = 40

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class TeacherA(nn.Module):
    """Convolve over LOB levels per time step, then model time with an LSTM.

    Input layout is (batch, time, 40), with channels at each level ordered as
    ask price, ask volume, bid price, bid volume. This is a DeepLOB-style
    baseline architecture and is not claimed to reproduce DeepLOB exactly.
    """

    def __init__(self, config: TeacherAConfig | None = None) -> None:
        super().__init__()
        self.config = config or TeacherAConfig()
        c = self.config
        if c.input_features != 40:
            raise ValueError("TeacherA expects exactly 40 LOB features")
        if not c.cnn_channels or any(ch <= 0 for ch in c.cnn_channels):
            raise ValueError("cnn_channels must contain positive channel widths")
        if c.cnn_kernel_size <= 0 or c.pooled_lob_levels <= 0:
            raise ValueError("CNN kernel and pooled level counts must be positive")
        if c.lstm_hidden_size <= 0 or c.lstm_layers <= 0:
            raise ValueError("LSTM hidden size and layer count must be positive")

        layers: list[nn.Module] = []
        in_channels = 4
        for out_channels in c.cnn_channels:
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size=c.cnn_kernel_size,
                        padding=c.cnn_kernel_size // 2,
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.GELU(),
                ]
            )
            in_channels = out_channels
        self.lob_cnn = nn.Sequential(*layers)
        self.level_pool = nn.AdaptiveAvgPool1d(c.pooled_lob_levels)
        lstm_input_size = c.cnn_channels[-1] * c.pooled_lob_levels
        self.temporal_lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=c.lstm_hidden_size,
            num_layers=c.lstm_layers,
            batch_first=True,
            dropout=c.dropout if c.lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(c.dropout),
            nn.Linear(c.lstm_hidden_size, c.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 40:
            raise ValueError(f"Expected input shape (batch, time, 40), got {tuple(x.shape)}")
        batch, steps, _ = x.shape
        lob = x.reshape(batch, steps, 10, 4).reshape(batch * steps, 10, 4).transpose(1, 2)
        spatial = self.level_pool(self.lob_cnn(lob)).flatten(start_dim=1)
        temporal = spatial.reshape(batch, steps, -1)
        output, _ = self.temporal_lstm(temporal)
        return self.classifier(output[:, -1, :])


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
