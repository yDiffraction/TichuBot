"""TPU crash and collective-order regressions, without requiring a TPU."""
from types import SimpleNamespace

import pytest
import torch

from tichubot.env import tensor_env as te
from tichubot.rl.ppo import ppo


@pytest.mark.parametrize("device", ["cpu", "xla:0"])
def test_padding_does_not_read_parameter_storage(device):
    class Parameter:
        def data_ptr(self):
            raise RuntimeError("Cannot access data pointer")

    module = SimpleNamespace(parameters=lambda: [Parameter()])
    heads = SimpleNamespace(modules=lambda: {"play": module})
    driver = te.TensorDriver.__new__(te.TensorDriver)
    driver.device = torch.device(device)
    driver.sides = (SimpleNamespace(heads=heads),)

    assert driver._weights() == ()


def test_capture_still_tracks_parameter_storage(monkeypatch):
    monkeypatch.setattr(te, "_backend", lambda device: object())
    module = torch.nn.Linear(2, 1)
    heads = SimpleNamespace(modules=lambda: {"play": module})
    driver = te.TensorDriver.__new__(te.TensorDriver)
    driver.device = torch.device("cpu")
    driver.sides = (SimpleNamespace(heads=heads),)

    before = driver._weights()
    assert before == tuple(p.data_ptr() for p in module.parameters())
    with torch.no_grad():
        module.weight.add_(1)
    assert driver._weights() == before
    module.weight = torch.nn.Parameter(module.weight.clone())
    assert driver._weights() != before


@pytest.mark.parametrize("real", [4096, 4095, 0])
def test_head_collectives_match_even_when_only_some_ranks_need_padding(real):
    class Stream:
        static = True

        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def pad_to(self, n):
            return Stream(n)

    class Group:
        def __init__(self):
            self.calls = []

        def min_int(self, value):
            self.calls.append(("min", value))
            return 0  # Another rank has no records, so all ranks must stop.

        def sum_int(self, value):
            self.calls.append(("sum", value))
            return 8191

    group = Group()
    assert ppo.update_head("grand", None, None, Stream(real), minibatch=4096,
                           scaler=object(), dist=group) == {}
    assert group.calls == [("min", 1 if real else 0), ("sum", real)]


def test_padded_schedule_reports_real_global_count():
    group = SimpleNamespace(min_int=lambda n: n, sum_int=lambda n: n * 8)
    assert ppo._schedule(4096, 4096, group, True,
                         record_count=4095) == (1, 4095 * 8)
