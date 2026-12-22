"""core.DeadbandGate: dead time on opening from a re-centered spool or reversing, none for an open valve."""

import torch

from hydraulic_controller_v1.core import DeadbandGate


def run(seq, **kw):
    g = DeadbandGate(1, "cpu", **kw)
    g.ticks[0, 0] = torch.tensor([2, 3])  # boom: - waits 2 ticks, + waits 3
    return [round(g(torch.tensor([[x, 0.0, 0.0]]))[0, 0].item(), 3) for x in seq]


def test_every_closure_recenters():
    seq = [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.02, 0.5]
    assert run(seq, min_closed=1) == [0, 0, 0, 0, 0.5, 0.5, 0.6, 0, 0, 0, 0, 0.5, 0, 0, -0.5, -0.5, 0.02, 0]


def test_short_closure_keeps_the_spool_open():
    seq = [0, 0.5, 0.5, 0.5, 0.5, 0, 0, 0.5, -0.5, -0.5, -0.5, 0, 0, 0, -0.5, -0.5, -0.5]
    assert run(seq, min_closed=3) == [0, 0, 0, 0, 0.5, 0, 0, 0.5, 0, 0, -0.5, 0, 0, 0, 0, 0, -0.5]


def test_zero_ticks_is_identity():
    g = DeadbandGate(4, "cpu")
    u = torch.rand(50, 4, 3) * 2 - 1
    assert torch.equal(torch.stack([g(x) for x in u]), u)
