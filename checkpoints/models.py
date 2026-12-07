"""Short names for checkpoints in this folder.

Every CLI takes these names instead of paths.  The name on the left is what the
CLIs accept, the string on the right is the file in this folder.  Runs saved by
PPO need no entry: they resolve by stem (``ppo_r4_2800``).

    python -m tichubot.weights --all     # download the released weights
    python -m tichubot.checkpoints       # what is defined, and what is on disk
"""

# --------------------------------------------------------------- play policies
bc = "bc_2_loss_0.7497.pt"          # behavioural cloning

# ------------------------------------------- auxiliary heads (train_aux_bc.py)
aux_tichu = "aux_tichu.pt"
aux_grand_tichu = "aux_grand_tichu.pt"
aux_schupf = "aux_schupf.pt"


# Collected from the assignments above so that adding a model stays a one-liner.
MODELS = {name: value for name, value in list(globals().items())
          if not name.startswith("_") and isinstance(value, str)}
