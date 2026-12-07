"""JAX rewrite of the tensor PPO pipeline; see docs/jax_design.md.

Torch-free at runtime. The pure-Python reference in ``tichubot.game`` /
``tichubot.actions`` supplies constants and is the test oracle.
"""
