"""Marks the test files that take minutes as ``slow``; CI runs ``-m "not slow"``."""
import pytest

SLOW_FILES = {
    "test_tensor_env.py",
    "test_tensor_ppo.py",
    "test_ppo_resume.py",
    "test_ppo_scaling.py",
    "test_ppo_tpu_safety.py",
    "test_probe.py",
    "test_xla_rules.py",
}
SLOW_DIRS = {"test_mcts"}


def pytest_collection_modifyitems(items):
    for item in items:
        path = item.path
        if path.name in SLOW_FILES or path.parent.name in SLOW_DIRS:
            item.add_marker(pytest.mark.slow)
