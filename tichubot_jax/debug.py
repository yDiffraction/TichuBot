"""Guards that turn TPU failure modes into CPU test failures."""
from __future__ import annotations

import contextlib
import functools

import jax
from jax import monitoring
from jax.experimental import checkify

_COMPILES = [0]
_EVENT = "/jax/core/compile/backend_compile_duration"


def _on_event(name: str, _secs: float, **_kw) -> None:
    if name == _EVENT:
        _COMPILES[0] += 1


monitoring.register_event_duration_secs_listener(_on_event)


def compile_count() -> int:
    """Backend compiles so far in this process."""
    return _COMPILES[0]


@contextlib.contextmanager
def assert_no_recompile(allowed: int = 0):
    """Fail if the block compiles more than *allowed* programs."""
    before = _COMPILES[0]
    yield
    n = _COMPILES[0] - before
    if n > allowed:
        raise AssertionError(f"{n} compiles inside a block allowed {allowed}")


ERRORS = checkify.index_checks | checkify.nan_checks | checkify.div_checks


def checkified(fn, errors=ERRORS):
    """``fn`` jitted under checkify; raises on OOB index, NaN or division by 0.

    JAX clamps out-of-bounds gathers and drops out-of-bounds scatters silently,
    so this is the only place such a bug becomes visible.
    """
    checked = jax.jit(checkify.checkify(fn, errors=errors))

    @functools.wraps(fn)
    def run(*args, **kwargs):
        err, out = checked(*args, **kwargs)
        err.throw()
        return out

    return run


def no_transfers():
    """Disallow implicit host<->device transfers inside the block."""
    return jax.transfer_guard("disallow")
