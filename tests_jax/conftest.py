"""8 fake CPU devices, x64 off, strict dtype promotion; every test marked ``jax``."""
import os

_flag = "--xla_force_host_platform_device_count=8"
if _flag not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + _flag).strip()
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import pytest  # noqa: E402

jax.config.update("jax_enable_x64", False)
jax.config.update("jax_numpy_dtype_promotion", "strict")


FAST_FILES = {"test_scaffolding.py", "test_m1_encode.py", "test_m1_moves.py",
              "test_m2_engine.py"}


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests_jax" in str(item.fspath):
            item.add_marker(pytest.mark.jax)
            if item.path.name not in FAST_FILES:
                item.add_marker(pytest.mark.slow)
