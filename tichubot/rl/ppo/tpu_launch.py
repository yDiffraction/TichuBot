"""Start :func:`tichubot.rl.ppo.ppo.main` once per TPU core.

    PJRT_DEVICE=TPU python -m tichubot.rl.ppo.tpu_launch

That is the whole module.  ``torch_xla.launch`` forks one process per chip and
places it before any of them import a device, which is the half
:func:`~tichubot.env.distributed.setup` cannot do for itself -- it reads the
ordinals back out of ``torch_xla.runtime`` afterwards.

``torchrun`` works too and needs nothing here::

    PJRT_DEVICE=TPU torchrun --nproc-per-node 8 -m tichubot.rl.ppo.ppo

It sets ``WORLD_SIZE``/``RANK``/``LOCAL_RANK``, which ``setup`` prefers when
they are there.  This module exists for the case where they are not, which is
the one Kaggle's TPU image hands you.

Note what ``--parallel`` means under either.  It is a **rank's own** device
batch and ``--rounds-per-iter`` is the total across ranks, so eight cores want
an eighth of the ``parallel`` a single card was run at, not the same number --
the deals an iteration averages over stay put while each core holds an eighth of
the rollout.  That is also what keeps a run inside 16 GB a core.
"""
from __future__ import annotations


def _worker(_index: int = 0) -> None:
    """One rank.  The index is the launcher's; ``setup`` asks the runtime."""
    from tichubot.rl.ppo.ppo import main
    main()


def launch() -> None:
    # xmp.spawn places its children through the same setdefault-based topology
    # configuration the torchrun rendezvous uses, so a placement left in the
    # environment by the image beats the one being computed here.  The children
    # inherit this environment, so clearing it once, here, is enough.
    from tichubot.tpu import clear_process_topology
    dropped = clear_process_topology()
    if dropped:
        print(f"[tpu_launch] cleared pre-set TPU placement: {', '.join(dropped)}",
              flush=True)
    import torch_xla
    launcher = getattr(torch_xla, "launch", None)
    if launcher is not None:
        launcher(_worker)
        return
    # torch_xla < 2.3 spells it this way, and still does under the new name.
    import torch_xla.distributed.xla_multiprocessing as xmp
    xmp.spawn(_worker, args=())


if __name__ == "__main__":
    launch()
