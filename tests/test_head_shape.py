"""DualMTPHead is the 2-layer low-rank draft head — pin its shape contract."""

import torch

from dualmtp.models.modules import DualMTPHead


def test_head_forward_shape():
    H, V, R = 8, 16, 4
    head = DualMTPHead(H, V, rank=R)
    y = head(torch.randn(2, 3, H))
    assert tuple(y.shape) == (2, 3, V), y.shape


def test_head_two_linear_layers():
    """The live head is exactly Linear(H,R)->Linear(R,V), bias-free."""
    head = DualMTPHead(8, 16, rank=4)
    layers = list(head.head)
    assert len(layers) == 2
    assert (
        isinstance(layers[0], torch.nn.Linear)
        and not layers[0].bias is not None
        or layers[0].bias is None
    )
    # bias-free
    assert layers[0].bias is None and layers[1].bias is None
    # low-rank factorization shapes
    assert layers[0].weight.shape == (4, 8)
    assert layers[1].weight.shape == (16, 4)
