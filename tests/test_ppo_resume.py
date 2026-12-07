"""What a resume carries over besides the weights.

Five ``state_dict``s and an entropy floor go into one ``_opt.pt`` beside the
checkpoint, because neither is recoverable from the weights: Adam's moments are
an average over the last hundreds of gradients, and the floor's targets were
read off the warm start at the first policy iteration of the *original* run, so
a resume measuring its own rollouts would set them from a policy the controller
has already moved.

The other half of it is that the file is optional.  Every checkpoint written
before it existed is five files and no sixth, and those have to keep resuming —
on fresh moments, which is what they always did.  That is what most of this
file is about.
"""
import argparse
import tempfile
from pathlib import Path

import torch

from tichubot.rl.ppo import ppo


def tiny_pair():
    """A one-parameter stand-in per head, so a step costs nothing.

    ``save_train_state`` only ever asks the six optimisers for a state_dict, so
    what is under them does not have to be the real architecture — and the real
    play head is 99% of a checkpoint's bytes.
    """
    modules = {kind: torch.nn.Linear(3, 2) for kind in ppo.KINDS}
    opts = {kind: torch.optim.AdamW(module.parameters(), lr=1e-3)
            for kind, module in modules.items()}
    critic, critic2 = torch.nn.Linear(3, 1), torch.nn.Linear(3, 1)
    return (modules, opts, critic,
            torch.optim.AdamW(critic.parameters(), lr=7e-4),
            torch.optim.AdamW(critic2.parameters(), lr=7e-4))


def step_all(modules, opts, critic, opt_critic, n=3):
    """*n* real optimiser steps, so the moments are something to compare."""
    for _ in range(n):
        for kind, module in modules.items():
            opts[kind].zero_grad()
            module(torch.ones(1, 3)).sum().backward()
            opts[kind].step()
        opt_critic.zero_grad()
        critic(torch.ones(1, 3)).sum().backward()
        opt_critic.step()


def moments(opt) -> list:
    """``exp_avg``/``exp_avg_sq`` per parameter, flattened for comparison."""
    return [state[key].clone()
            for state in opt.state_dict()["state"].values()
            for key in ("exp_avg", "exp_avg_sq")]


def test_the_optimiser_state_and_the_floor_survive_a_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        original, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            modules, opts, critic, opt_critic, opt_critic2 = tiny_pair()
            step_all(modules, opts, critic, opt_critic)
            floor = ppo.EntropyFloor(fraction=0.7, lr=0.05, init=0.01)
            for kind in ppo.KINDS:
                floor.observe(kind, 0.6)          # sets the target
                floor.observe(kind, 0.2)          # and moves the coefficient
            ppo.save_train_state(opts, opt_critic, opt_critic2, floor, "ppo_r1", 100)

            # A fresh run of the same shape, the way a resume builds one.
            _, fresh_opts, fresh_critic, fresh_opt_critic, fresh_opt_critic2 = tiny_pair()
            fresh_floor = ppo.EntropyFloor(fraction=0.7, lr=0.05, init=0.01)
            path = str(Path(tmp) / "ppo_r1_100_opt.pt")
            assert ppo.load_train_state(path, fresh_opts, fresh_opt_critic,
                                        fresh_opt_critic2, fresh_floor)

            for kind in ppo.KINDS:
                for was, now in zip(moments(opts[kind]), moments(fresh_opts[kind])):
                    assert torch.equal(was, now)
            assert moments(fresh_opt_critic), "the critic's moments too"
            for was, now in zip(moments(opt_critic), moments(fresh_opt_critic)):
                assert torch.equal(was, now)
            assert fresh_floor.coef == floor.coef
            assert fresh_floor.target == floor.target
        finally:
            ppo.CKPT_DIR = original


def test_a_checkpoint_without_an_opt_file_still_starts():
    """The backwards compatibility: no file, no error, fresh moments."""
    _, opts, _, opt_critic, opt_critic2 = tiny_pair()
    floor = ppo.EntropyFloor(fraction=0.7, lr=0.05, init=0.01)

    assert not ppo.load_train_state("", opts, opt_critic, opt_critic2, floor)
    assert not ppo.load_train_state("checkpoints/ppo_r9_999_opt.pt", opts,
                                    opt_critic, opt_critic2, floor)
    assert all(not opt.state_dict()["state"] for opt in opts.values())
    assert floor.coef == {kind: 0.01 for kind in ppo.KINDS} and not floor.target


def test_the_learning_rate_comes_from_the_command_line_not_the_file():
    """A saved param group carries its lr; restoring it would ignore --lr-policy."""
    with tempfile.TemporaryDirectory() as tmp:
        original, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            modules, opts, critic, opt_critic, opt_critic2 = tiny_pair()
            step_all(modules, opts, critic, opt_critic)
            ppo.save_train_state(opts, opt_critic, opt_critic2,
                                 ppo.EntropyFloor(0.7), "ppo_r1", 100)

            _, fresh_opts, fresh_critic, fresh_opt_critic, fresh_opt_critic2 = tiny_pair()
            for opt in (*fresh_opts.values(), fresh_opt_critic):
                for group in opt.param_groups:
                    group["lr"] = 5e-5
            ppo.load_train_state(str(Path(tmp) / "ppo_r1_100_opt.pt"),
                                 fresh_opts, fresh_opt_critic, fresh_opt_critic2,
                                 ppo.EntropyFloor(0.7))

            for opt in (*fresh_opts.values(), fresh_opt_critic):
                assert [g["lr"] for g in opt.param_groups] == [5e-5]
                assert opt.state_dict()["state"], "and the moments still arrived"
        finally:
            ppo.CKPT_DIR = original


def test_a_saved_optimiser_that_no_longer_fits_is_skipped_not_raised():
    """An architecture change is one head starting fresh, not a dead run."""
    with tempfile.TemporaryDirectory() as tmp:
        original, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            modules, opts, critic, opt_critic, opt_critic2 = tiny_pair()
            step_all(modules, opts, critic, opt_critic)
            ppo.save_train_state(opts, opt_critic, opt_critic2,
                                 ppo.EntropyFloor(0.7), "ppo_r1", 100)

            _, fresh_opts, _, fresh_opt_critic, fresh_opt_critic2 = tiny_pair()
            wider = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
            fresh_opts["play"] = torch.optim.AdamW(wider.parameters(), lr=1e-3)

            assert ppo.load_train_state(str(Path(tmp) / "ppo_r1_100_opt.pt"),
                                        fresh_opts, fresh_opt_critic,
                                        fresh_opt_critic2, ppo.EntropyFloor(0.7))
            assert not fresh_opts["play"].state_dict()["state"]
            assert fresh_opts["tichu"].state_dict()["state"]
        finally:
            ppo.CKPT_DIR = original


def test_a_different_entropy_target_drops_the_saved_targets():
    """--entropy-target is a setting, so a resume passing a new one means it."""
    floor = ppo.EntropyFloor(fraction=0.7, lr=0.05, init=0.01)
    floor.observe("play", 0.6)
    floor.observe("play", 0.2)
    saved = floor.state_dict()

    same = ppo.EntropyFloor(fraction=0.7, lr=0.05, init=0.01)
    same.load_state_dict(saved)
    assert same.target == floor.target

    moved = ppo.EntropyFloor(fraction=0.5, lr=0.05, init=0.01)
    moved.load_state_dict(saved)
    # The coefficient is where the run left it; the target is read again at the
    # next iteration, at the new fraction.
    assert moved.coef == floor.coef and not moved.target
    moved.observe("play", 0.6)
    assert abs(moved.target["play"] - 0.3) < 1e-9


def test_a_resume_finds_the_optimiser_state_beside_the_weights():
    with tempfile.TemporaryDirectory() as tmp:
        original, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            for name in ppo.SAVED | {ppo.OPT_STATE}:
                (Path(tmp) / f"ppo_r1_200_{name}.pt").touch()

            def start(**kwargs):
                args = dict(policy="checkpoints/bc_2.pt", tichu="", grand="",
                            schupf="", critic="", critic2="", resume="",
                            prefix="ppo")
                return ppo.resolve_start(argparse.Namespace(**(args | kwargs)))

            paths, _, _ = start(resume="auto")
            assert paths["opt"] == str(Path(tmp) / "ppo_r1_200_opt.pt")

            # Warm starting off the same save by path is the same continuation,
            # so it picks up the sibling file too.
            paths, _, _ = start(policy=str(Path(tmp) / "ppo_r1_200_play.pt"))
            assert paths["opt"] == str(Path(tmp) / "ppo_r1_200_opt.pt")

            # Starting from BC has no run's moments to continue.
            assert start()[0]["opt"] == ""
        finally:
            ppo.CKPT_DIR = original


def test_the_banner_names_the_optimiser_state_without_calling_it_cold():
    """It is the sixth path a run starts from, and reads as one."""
    with tempfile.TemporaryDirectory() as tmp:
        original, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            paths = ppo.resolve_start(argparse.Namespace(
                policy="", tichu="", grand="", schupf="", critic="", critic2="",
                resume="", prefix="ppo"))[0]
            banner = ppo.start_banner(paths, "ppo_r1", 0, iters=30, eval_every=100)
            assert "fresh Adam moments" in banner
            assert banner.count("cold") == len(ppo.SAVED)
            assert "ppo_r1_30_" in banner and "opt}" in banner
        finally:
            ppo.CKPT_DIR = original
