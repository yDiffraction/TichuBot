"""One process per card, and the four collectives that keeps a run honest.

    torchrun --nproc-per-node 2 -m tichubot.rl.ppo.ppo --env tensor \
        --parallel 8192 --rounds-per-iter 16384 --iters 250

On a TPU the same shape, one process per chip, either through torchrun under
PJRT or through ``tichubot.rl.ppo.tpu_launch`` where the environment is not
set for you -- see that module.  The backend becomes ``xla``, and the three
places that care are :attr:`Dist.comm_device` (a collective there is a node in
the graph, so it cannot take a host tensor), :meth:`Dist.device` (every process
sees its own chip as ``xla:0``, so the local-rank suffix below is wrong there)
and :meth:`Dist.broadcast_object`.

The tensor path has no worker pool — there is no Python inner loop left to
spread — so a second card is only reachable by running the whole iteration twice
over, once per rank, and averaging the gradients.  That fits the box this is
aimed at exactly: two T4s and two cores, one core driving each card.  A rank's
``--parallel`` is its *own* device batch and ``--rounds-per-iter`` is the total
across ranks, so the deals an iteration averages over double while the wall clock
does not.

Not DDP, deliberately.  DDP wants to own the forward, and the four heads here are
handed around as bare modules by seven other things — ``freeze_heads`` deepcopies
them, ``save_heads`` writes their ``state_dict``, ``agent_from`` wraps them for
the evaluation duel, and :class:`~tichubot.rl.ppo.tensor_env.HeadActor` plays
with them.  Wrapping would have leaked into all of it for one thing: an
all-reduce after the backward, which is :meth:`Dist.average_grads` and is nine
lines.  What is given up is DDP's bucketed overlap, and at ``--minibatch 8192``
that is ~120 reductions of 6 MB an iteration — small against what it is buying.

Three things have to be identical on every rank or the ranks silently diverge,
and each is answered here rather than left to luck:

* **The parameters.**  They start identical (same warm start, same seed) and stay
  identical because every step is taken on an averaged gradient.  Nothing is
  broadcast per iteration; :meth:`average_grads` is what maintains the invariant.
* **The number of steps.**  Ranks collect slightly different record counts, so
  ``ceil(n / minibatch)`` differs, and a rank that runs one extra minibatch is a
  rank waiting on a collective that never comes.  :meth:`min_int` settles it
  before the epochs start — the busier rank drops its tail, which is under one
  minibatch in ~100 000 records.
* **The control state.**  :class:`~tichubot.rl.ppo.EntropyFloor` is a controller
  driven by measured entropy, so a per-rank entropy would make each rank tune a
  different coefficient.  The entropy is summed across ranks before it is divided
  by the global record count, which makes the input — and so the coefficient —
  the same number everywhere without a broadcast.

With ``WORLD_SIZE`` unset, every method here is a branch and a return.  That is
the case the tests and every single-card run take, and it is why nothing above
``main`` needs to know whether this is on.
"""
from __future__ import annotations

import datetime
import itertools
import os
import weakref
from dataclasses import dataclass

import torch
import torch.distributed as dist

from tichubot.tpu import (clear_process_topology, mark_step,
                           runtime_initialized, xla_available, xla_device)

__all__ = ["Dist", "setup", "shutdown"]

#This is correct, dont care what the other docstrings say
TIMEOUT = datetime.timedelta(minutes=15)


#: One flat gradient buffer per module, kept for the run.  Weak, so freezing a
#: snapshot of the heads and dropping it does not pin a buffer for a module that
#: is gone; keyed on the module because that is what :meth:`Dist.average_grads`
#: is handed and the shapes behind it never change after the first backward.
_FLAT: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: A fresh tag per object broadcast, so two rounds cannot meet in the
#: rendezvous store.  Every rank calls :meth:`Dist.broadcast_object` the same
#: number of times in the same order -- anything else is a hang already -- so
#: the counters agree without being told.
_ROUND = itertools.count()


def _flat_views(module, grads):
    """``(buffer, views onto it)`` shaped like *grads*, or None to use the slow path.

    The views are what makes the round trip two ``_foreach`` copies: each one is
    a slice of the buffer wearing a gradient's shape, so gathering and scattering
    are both a plain copy and neither allocates.  ``None`` is returned when the
    gradients are not all one dtype, which a single flat buffer cannot hold — it
    does not happen under the model-type policy in ``rl/models/model_type.py``,
    where a whole module is built in one declared dtype so its parameters and
    therefore its gradients are uniform, but the caller is not the right place to
    find that out.  Note the guarantee is *per module*, which is the granularity
    this is keyed on: a bundle may put two heads in two dtypes and each still
    gets its own single-dtype buffer.
    """
    dtype = grads[0].dtype
    if any(g.dtype is not dtype for g in grads):
        return None
    signature = tuple((g.device, tuple(g.shape)) for g in grads)
    held = _FLAT.get(module)
    if held is None or held[0] != signature:
        flat = torch.empty(sum(g.numel() for g in grads), dtype=dtype,
                           device=grads[0].device)
        views, at = [], 0
        for grad in grads:
            views.append(flat[at : at + grad.numel()].view_as(grad))
            at += grad.numel()
        held = _FLAT[module] = (signature, flat, views)
    return held[1], held[2]


@dataclass(frozen=True)
class Dist:
    """The process group as the handful of questions the update asks it.

    The default instance is the single-process case and every method short
    circuits on it, so callers never branch on ``enabled`` themselves.
    """

    rank: int = 0
    world: int = 1
    local_rank: int = 0
    backend: str = ""

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def is_main(self) -> bool:
        """Whether this rank owns stdout, the checkpoints and the evaluation."""
        return self.rank == 0

    @property
    def comm_device(self) -> torch.device:
        """Where a collective's payload has to live.

        NCCL will not take host memory, and the ``xla`` backend will not take
        anything *but* device memory: a collective there is a node in the graph
        the compiler is building, so a CPU tensor has nothing to lower to.  Gloo
        is the one that wants the host.
        """
        if self.backend == "nccl":
            return torch.device("cuda", self.local_rank)
        if self.backend == "xla":
            return torch.device(xla_device())
        return torch.device("cpu")

    def device(self, resolved: str) -> str:
        """The device string this rank trains on, given what ``--device`` resolved to.

        ``cuda`` becomes ``cuda:<local rank>``: torchrun gives one process per
        card and the whole scheme rests on each of them staying on its own.  A
        device that already names an index is left alone, which is what makes
        ``--device cuda:1`` still mean what it says on a single-process run.

        ``xla`` is the exception and must not take the same suffix.  PJRT binds
        a process to one chip *before* it starts, and every process then sees
        that chip as ``xla:0`` whatever its global ordinal is -- so rank 3
        asking for ``xla:3`` is asking for a device that is not there.
        """
        parsed = torch.device(resolved)
        if parsed.type == "xla":
            # Single-process too: tensors report ``xla:0``, so a bare "xla" would
            # compare unequal to their own device.
            return xla_device()
        if not self.enabled:
            return resolved
        if parsed.type == "cpu" or parsed.index is not None:
            return resolved
        return f"{parsed.type}:{self.local_rank}"

    # ------------------------------------------------------------ collectives

    def sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        """In-place sum across ranks of a tensor already on the training device."""
        if self.enabled:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def min_int(self, value: int) -> int:
        """The smallest *value* any rank holds — the shared minibatch count."""
        return min(self._gather_int(value))

    def sum_int(self, value: int) -> int:
        """The total across ranks, for the global record count and the log."""
        return sum(self._gather_int(value))

    def _gather_int(self, value: int) -> list[int]:
        """Every rank's *value*, in rank order, gathered by a SUM all-reduce.

        SUM because a TPU emulates int64 and lowers only SUM for it: a MIN
        all-reduce there fails at the host read ("Supported lowering only of
        Sum all reduce").  Each rank fills its own slot of a host list, so the
        program is the same on every rank and only the data differs.
        """
        if not self.enabled:
            return [value]
        slots = [0] * self.world
        slots[self.rank] = value
        held = torch.tensor(slots, dtype=torch.int64, device=self.comm_device)
        dist.all_reduce(held, op=dist.ReduceOp.SUM)
        return [int(v) for v in held.tolist()]

    def average_grads(self, module) -> None:
        """Every parameter's gradient replaced by its mean over the ranks.

        Flattened into one buffer first, because the cost of a small all-reduce
        is almost all latency and this module has twenty-odd parameter tensors.
        Called between the backward and the unscale so that fp16's overflow check
        sees the *same* gradients on every rank — otherwise one rank could take a
        step the other skipped, and the shared-parameter invariant this whole
        file exists to hold would be gone by the second iteration.

        The buffer is held across calls and the gathers are ``_foreach`` ops, so
        the whole thing is three launches rather than two per parameter tensor.
        That is not a micro-optimisation at this call site: it runs once per
        optimiser step, and an iteration takes on the order of a thousand of
        them, so the ``cat`` and the copy-back loop this replaced were tens of
        thousands of launches an iteration on a host that is already the ceiling.
        """
        if not self.enabled:
            return
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        if not grads:
            return
        views = _flat_views(module, grads)
        if views is None:                       # mixed dtypes; the old way still works
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(self.world)
            at = 0
            for grad in grads:
                n = grad.numel()
                grad.copy_(flat[at : at + n].view_as(grad))
                at += n
            return
        flat, per_param = views
        torch._foreach_copy_(per_param, grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(self.world)
        torch._foreach_copy_(grads, per_param)

    def broadcast_object(self, obj):
        """Rank 0's *obj* on every rank; used for what it resolved off the disk."""
        if not self.enabled:
            return obj
        if self.backend == "xla":
            return self._broadcast_object_xla(obj)
        box = [obj if self.is_main else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def _broadcast_object_xla(self, obj):
        """:meth:`broadcast_object` through torch_xla's rendezvous, not the graph.

        The XLA backend has no broadcast, and two attempts to build one out of
        what it does have failed the same way: an empty buffer on the non-root
        ranks, surfacing a couple of lines later as ``EOFError`` out of
        ``pickle``.  Neither was about the buffer.  A collective is a node in
        the program the compiler builds and every replica has to run the *same*
        program for one to line up -- and both attempts branched on ``is_main``
        while building the tensors the collective ran over (``torch.empty``
        against real bytes, then ``zeros`` against ``zeros + len``, a literal
        folded into rank 0's graph alone).  The ranks were not running the same
        program, so rank 0's contribution never arrived.

        ``xm.rendezvous`` is the primitive for this.  It moves bytes through the
        distributed runtime's store rather than through the graph, so shapes,
        literals and step boundaries stop being able to break it.  It is a
        barrier, which this call already was.
        """
        import pickle
        rendezvous = _xla_rendezvous()
        if rendezvous is None:                  # torch_xla older than it
            return self._broadcast_object_sums(obj)
        payload = pickle.dumps(obj) if self.is_main else b""
        # Nothing pending on any rank before a host-side barrier; the same call
        # on every one of them, so it cannot be what makes them differ.
        mark_step()
        # One entry per replica, in ordinal order, so rank 0's is the first.
        seen = rendezvous(f"tichu-broadcast-{next(_ROUND)}", payload) or ()
        held = bytes(seen[0]) if seen else b""
        if not held:
            raise RuntimeError(
                f"the XLA rendezvous handed back nothing for rank 0's payload "
                f"({len(seen)} of {self.world} replicas answered); this is rank "
                f"{self.rank}")
        return pickle.loads(held)

    def _broadcast_object_sums(self, obj):
        """The same thing as two sums, for a torch_xla without a rendezvous.

        Every rank builds both tensors the same way -- a host list of the same
        length transferred to the device -- so the program is identical
        everywhere and only the data in it differs, which is the whole of what
        went wrong before.  The payload is spread one byte to an ``int64`` lane
        because the reduction is a sum and a byte-wide one would wrap; at this
        size, a handful of paths, the eightfold width is nothing.
        """
        import pickle
        payload = pickle.dumps(obj) if self.is_main else b""
        device = self.comm_device
        mark_step()
        size = torch.tensor([len(payload)], dtype=torch.int64, device=device)
        dist.all_reduce(size, op=dist.ReduceOp.SUM)
        mark_step()
        n = int(size.item())
        if n == 0:
            raise RuntimeError(
                f"the XLA all-reduce lost rank 0's payload length: rank "
                f"{self.rank} of {self.world} read 0 bytes to expect")
        held = torch.tensor(list(payload) if self.is_main else [0] * n,
                            dtype=torch.int64, device=device)
        dist.all_reduce(held, op=dist.ReduceOp.SUM)
        mark_step()
        raw = bytes(bytearray(held.cpu().tolist()))
        if len(raw) != n or not any(raw):
            raise RuntimeError(
                f"the XLA all-reduce lost rank 0's payload: rank {self.rank} of "
                f"{self.world} got {len(raw)} bytes where {n} were announced")
        return pickle.loads(raw)

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()


def _xla_rendezvous():
    """``xm.rendezvous`` if this torch_xla carries it, else None.

    Asked this way on purpose: it is the same answer on every rank, because it
    is the same install everywhere.  Falling back on an *exception* out of the
    call would not be -- a rank that fell back while the others did not would
    leave half the group in a rendezvous and half in an all-reduce, which is a
    hang rather than the error it was meant to soften.  So anything raised by
    the rendezvous itself is left to propagate.
    """
    try:
        import torch_xla.core.xla_model as xm
    except ImportError:
        return None
    return getattr(xm, "rendezvous", None)


def _one_device_per_rank() -> None:
    """Fail now if this process owns more than one XLA device.

    The whole scheme here is one rank per device: :meth:`Dist.device` hands back
    the process's own ``xla:0`` and every collective is a device-to-device one.
    A v2 or v3 TPU breaks that assumption -- those chips carry two cores each,
    torch_xla drives them with two *threads* in one process (its "V3-8
    threading" note), and both threads would run this file's ``setup`` against
    the one default process group.  What that produces is a double
    ``init_process_group`` and, if it gets past that, ranks that disagree about
    who is who.  Better said here, in one line, than found at the first barrier.
    """
    import torch_xla.runtime as xr
    owned = xr.addressable_device_count()
    if owned > 1:
        raise RuntimeError(
            f"this rank addresses {owned} XLA devices and the distributed path "
            f"here is one device per process.  That is a v2/v3 TPU, where a chip "
            f"carries two cores and torch_xla drives them with two threads in "
            f"one process; run single-process on it (leave WORLD_SIZE unset), "
            f"or use a v4+ TPU where a process gets one core")


def _one_process_per_chip() -> None:
    """Fail now if torchrun started a number of ranks the TPU has no chips for.

    The rendezvous hands each rank one chip by index -- ``TPU_VISIBLE_CHIPS`` is
    set to the local rank -- so ``--nproc-per-node`` is not a free choice the way
    it is on a card: it is the chip count or it is nothing.  Ask for more and the
    surplus ranks open PJRT against a chip that is not there, which is a C++
    abort several frames inside libtpu rather than anything Python can catch.
    Counting chips reads the PCI bus and does not open the runtime, so this is
    still safe to ask at this point in the sequence.
    """
    try:
        from torch_xla._internal import tpu as _tpu
        chips = _tpu.num_available_chips()
    except Exception:                       # not a TPU, or a layout we don't know
        return
    if not chips:
        return
    ranks = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")))
    if ranks != chips:
        raise RuntimeError(
            f"torchrun started {ranks} ranks on this host and it has {chips} TPU "
            f"chips.  Each rank is given one chip by index, so the two have to "
            f"match: run --nproc-per-node {chips}")


def _checked(group: Dist) -> Dist:
    """*group*, once one reduction and one broadcast have given the right answer.

    Every collective in this file reads its result out of the tensor it was
    handed, so a collective that silently does nothing is indistinguishable
    from one that worked: an absent sum is zero, an absent min is the local
    value, and :meth:`Dist.average_grads` would leave every rank stepping on
    its own gradient for a whole run without a word.  Only
    :meth:`Dist.broadcast_object` fails loudly, and only because ``pickle`` is
    downstream of it.  Two collectives with an answer known in advance is what
    stands between that and finding out afterwards.

    It has to be harmless on the machine it cannot be rehearsed on, so it is
    one ``(1,)``-shaped reduction and one broadcast of a pair, before a model
    exists: no RNG, nothing held, and on XLA a tiny program compiled once.
    ``TICHU_NO_DIST_CHECK`` skips it, for the day this is itself the thing that
    is wrong.
    """
    if os.environ.get("TICHU_NO_DIST_CHECK"):
        return group
    probe = torch.tensor([group.rank + 1], dtype=torch.int64,
                         device=group.comm_device)
    dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    mark_step()
    got, want = int(probe.item()), group.world * (group.world + 1) // 2
    if got != want:
        raise RuntimeError(
            f"[dist] the {group.backend} all-reduce is not reducing: rank "
            f"{group.rank} summed 1..{group.world} to {got}, not {want}.  "
            f"Every collective here reads its answer out of the tensor it "
            f"passed in, so this would otherwise be a run that averages "
            f"nothing and says nothing")
    token = ("tichu", group.world)
    seen = group.broadcast_object(token if group.is_main else None)
    if seen != token:
        raise RuntimeError(
            f"[dist] rank 0's object did not arrive: rank {group.rank} of "
            f"{group.world} got {seen!r}, not {token!r}")
    if group.is_main:
        print(f"[dist] collectives ok: {group.world} ranks over "
              f"{group.backend}", flush=True)
    return group


def setup() -> Dist:
    """The process group from torchrun's environment, or the single-process default.

    ``WORLD_SIZE`` unset or 1 is the ordinary case and returns before touching
    :mod:`torch.distributed` at all, so importing this module costs nothing on a
    box that has one card.

    Two launchers set the three variables and one does not.  ``torchrun`` does,
    on CUDA and under PJRT alike.  ``torch_xla.launch`` / ``xmp.spawn`` places
    the ranks itself and leaves the environment empty, so a TPU run started that
    way has to be asked rather than read -- which is what the second block below
    is, and why it only fires when the environment is silent.

    On XLA the ``init_method`` below is not decoration.  A TPU process has to be
    told which chip is its own before it opens the runtime, through a handful of
    ``TPU_*`` variables, and *nothing under torchrun sets them by itself*:
    torch_xla configures the topology inside the ``xla://`` rendezvous handler,
    which is reached only by naming that ``init_method``.  Left at the default
    ``env://`` every rank asks for the whole board, the first one to arrive gets
    it, and the rest abort inside PJRT -- which is the crash this argument
    exists to prevent, and the reason the runtime must still be untouched when
    we get here.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    xla = xla_available()
    spawned = xla and "WORLD_SIZE" not in os.environ
    if spawned:
        # torch_xla.launch/xmp.spawn placed this rank and opened the runtime for
        # it already, so the ordinals are there to be read and the check below
        # costs nothing extra.
        import torch_xla.runtime as xr
        world = xr.world_size()
        rank = xr.global_ordinal()
        local_rank = xr.local_ordinal()
        if world > 1:
            _one_device_per_rank()
    if world <= 1:
        return Dist()

    if xla:
        # torch_xla registers its own backend and its own rendezvous, and does
        # the binding itself: a TPU rank is placed by the runtime rather than by
        # a set_device here.
        import torch_xla.distributed.xla_backend  # noqa: F401  (registers "xla")
        backend = "xla"
    else:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        # Before init_process_group, so NCCL binds this rank to its own card;
        # two ranks on one device is the classic way to deadlock the first
        # all-reduce.
        torch.cuda.set_device(local_rank)
    if backend != "xla":
        dist.init_process_group(backend=backend, timeout=TIMEOUT)
        return _checked(Dist(rank=rank, world=world, local_rank=local_rank,
                             backend=backend))

    if not spawned:
        _one_process_per_chip()
    if not spawned and runtime_initialized():
        # The rendezvous is the only thing that gets to place this process, and
        # it can only do that while PJRT is still closed.  Something opened it
        # first -- a device touched during import, a config that resolved one --
        # and the topology it read is the single-process one.  Say so, because
        # what happens otherwise is a SIGABRT several frames from here.
        raise RuntimeError(
            "the XLA runtime was already initialized before the process group "
            "was set up, so this rank is bound to the whole TPU rather than to "
            "its own chip.  Nothing may touch an XLA device before "
            "distributed.setup() under torchrun")
    if not spawned:
        # ...and the placement it computes is only used where the environment
        # has not already answered: torch_xla writes the TPU_* topology with
        # setdefault, so Kaggle's pre-set single-process one would survive the
        # rendezvous and abort this rank inside libtpu.  Clear it first.
        dropped = clear_process_topology()
        if dropped and rank == 0:
            print(f"[dist] cleared pre-set TPU placement: {', '.join(dropped)}",
                  flush=True)
    dist.init_process_group(backend="xla", init_method="xla://", timeout=TIMEOUT)
    # The rendezvous, not the environment, has the last word on XLA: it counts
    # ranks in devices, which on a chip that carries more than one core is not
    # the number of processes torchrun started.  Take the group's own view so a
    # disagreement cannot turn into an all-reduce over the wrong count.
    rank, world = dist.get_rank(), dist.get_world_size()
    _one_device_per_rank()
    return _checked(Dist(rank=rank, world=world, local_rank=local_rank,
                         backend=backend))


def shutdown() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
