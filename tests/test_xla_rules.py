"""The guard the three tensor suites run under, checked against the real crash.

No wave and no device here: :mod:`tests.xla_rules` is what the tensor suites
import to play *their* waves under torch_xla's ``cumsum`` rule, and these are the
few lines that say the guard still bites.  A rule that has quietly become a
no-op is worse than no rule, because the suites go on reporting green.

The shapes below are the two sites a TPU died on -- ``_Groups.__init__`` in the
tensor env and ``BatchState._mark_finished`` in the engine -- reduced to the
tensors that made them fail.
"""
import pytest
import torch

from tests.xla_rules import XlaDtypeError, xla_dtype_rules


def test_a_rank_built_off_a_mask_is_what_a_tpu_refuses():
    """``_Groups``' line, in three tensors: eager takes it, torch_xla does not."""
    onehot = torch.tensor([[True, False, True], [False, True, False]])

    # Eager upcasts the cumsum to int64, which is why every CPU run of the
    # tensor path was green while the TPU aborted on the first tick.
    assert (onehot.cumsum(dim=1) - 1).dtype is torch.int64

    with xla_dtype_rules():
        with pytest.raises(XlaDtypeError, match="keeps its input's dtype"):
            onehot.cumsum(dim=1)
        with pytest.raises(XlaDtypeError):
            torch.cumsum(onehot, dim=1)
        # The fix, and the only spelling that survives both: say the dtype.
        assert (onehot.cumsum(dim=1, dtype=torch.int32) - 1).dtype is torch.int32


def test_the_silent_half_is_caught_at_the_same_place():
    """``_mark_finished``' line, where nothing downstream would have complained.

    A bool cumsum that feeds an addition rather than a subtraction raises on
    neither backend -- it just stops being a running count on the TPU.  The rule
    has to catch it at the cumsum, because that is the only place it shows.
    """
    newly = torch.tensor([[False, True, False, True]])
    base = torch.zeros(1, 1, dtype=torch.int64)
    assert (base + newly.cumsum(dim=1)).dtype is torch.int64   # eager, silent

    with xla_dtype_rules():
        with pytest.raises(XlaDtypeError):
            base + newly.cumsum(dim=1)
        assert torch.equal(base + newly.cumsum(dim=1, dtype=torch.int32) - 1,
                           torch.tensor([[-1, 0, 0, 1]]))


def test_an_int_cumsum_is_left_alone():
    """The rule is about the bool upcast only; XLA promotes nothing else here."""
    counts = torch.tensor([2, 3, 4])
    with xla_dtype_rules():
        assert torch.equal(counts.cumsum(0) - counts, torch.tensor([0, 2, 5]))


def test_the_rule_comes_back_off_again():
    """A leaked patch would follow the suite into every module after it."""
    before = (torch.Tensor.cumsum, torch.cumsum)
    with xla_dtype_rules():
        assert torch.Tensor.cumsum is not before[0]
    assert (torch.Tensor.cumsum, torch.cumsum) == before
    assert torch.equal(torch.tensor([True, True]).cumsum(0),
                       torch.tensor([1, 2]))
