import torch
import torch.nn as nn


class DualMTPHead(nn.Module):
    """Two bias-free linear projections: hidden size -> rank -> vocabulary size."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 256,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.head = nn.Sequential(
            torch.nn.Linear(in_features, rank, bias=False),
            torch.nn.Linear(rank, out_features, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)
