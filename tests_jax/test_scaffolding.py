import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot_jax.debug import assert_no_recompile, checkified, no_transfers


def test_eight_cpu_devices_and_no_x64():
    assert len(jax.devices()) == 8
    assert jnp.arange(3).dtype == jnp.int32


def test_strict_promotion_rejects_mixed_ints():
    with pytest.raises(Exception):
        jnp.zeros(2, jnp.int8) + jnp.zeros(2, jnp.int32)


def test_assert_no_recompile_counts_compiles():
    f = jax.jit(lambda x: x + 1)
    f(jnp.ones(3))
    with assert_no_recompile():
        f(jnp.ones(3))
    with pytest.raises(AssertionError):
        with assert_no_recompile():
            f(jnp.ones(5))


def test_checkified_catches_oob_gather():
    f = checkified(lambda x, i: x[i])
    x = jnp.arange(4)
    assert int(f(x, jnp.int32(2))) == 2
    with pytest.raises(Exception):
        f(x, jnp.int32(7))


def test_no_transfers_blocks_implicit_upload():
    f = jax.jit(lambda x: x * 2)
    x = jnp.ones(3)
    f(x)
    with no_transfers():
        f(x)
        with pytest.raises(Exception):
            f(np.ones(3, np.float32))
