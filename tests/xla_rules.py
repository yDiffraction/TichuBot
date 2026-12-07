"""torch_xla's ``cumsum`` rule, enforced on whatever device the tests run on.

``torch_xla`` lowers ATen itself and skips the implicit promotions eager does in
its meta functions.  ``cumsum`` is the one that matters here: it passes ``dtype``
straight through and keeps a bool input bool, where eager upcasts it to int64.
Its sibling ``cumprod`` calls ``PromoteIntegralType``; ``cumsum`` does not.

Everything downstream of that is already policed by *both* backends or by
neither.  A bool that reaches a ``sub`` -- ``mask.cumsum(dim) - 1``, the rank
idiom -- is refused by eager as loudly as by XLA, which is exactly why the two
sites in the tensor path looked fine here and aborted the first TPU tick: on a
CPU the upcast happened first and the subtraction never saw a mask.  A bool that
reaches an ``add`` is refused by neither and quietly stops being a running count.
So the cumsum is the only place the difference is visible, and the only place
worth guarding.

Nothing here needs a TPU.  The rule is installed over ``torch`` for the duration
of a test, so the suites that already play waves are the ones that check it --
see :func:`enforce_xla_dtype_rules`, which is how the three tensor modules pick
it up without playing a wave of their own.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

__all__ = ["XlaDtypeError", "enforce_xla_dtype_rules", "xla_dtype_rules"]


class XlaDtypeError(RuntimeError):
    """What a TPU would have raised, or quietly miscounted, at this line."""


def _guard(fn):
    def wrapper(*args, **kwargs):
        tensor = args[0] if args else kwargs.get("input")
        if (torch.is_tensor(tensor) and tensor.dtype is torch.bool
                and kwargs.get("dtype") is None):
            raise XlaDtypeError(
                "torch_xla's `cumsum` keeps its input's dtype, so this one stays"
                " bool where eager upcasts it to int64: the `- 1` after it is a"
                " subtraction on a mask, which XLA refuses, and a `+` after it"
                " is a count that is no longer counting.  Pass dtype=.")
        return fn(*args, **kwargs)
    return wrapper


@contextmanager
def xla_dtype_rules():
    """Apply the rule to ``torch`` for the duration of the block."""
    method, functional = torch.Tensor.cumsum, torch.cumsum
    try:
        torch.Tensor.cumsum = _guard(method)
        torch.cumsum = _guard(functional)
        yield
    finally:
        torch.Tensor.cumsum, torch.cumsum = method, functional


@pytest.fixture(scope="module", autouse=True)
def enforce_xla_dtype_rules():
    """Autouse: import this name into a module and its waves obey the rule.

    Module-scoped and free -- the point is to check the tensor path the suites
    already exercise rather than to play another wave for it.
    """
    with xla_dtype_rules():
        yield
