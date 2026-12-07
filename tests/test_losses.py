"""Tests for IQL loss functions (Milestone 7)."""
import torch
import pytest
from tichubot.rl.losses import (
    awr_weights,
    expectile_loss,
    iql_v_loss,
    iql_q_loss,
    iql_pi_loss,
)


def test_expectile_loss_symmetric_at_half():
    """At tau=0.5 expectile reduces to standard MSE/2."""
    diff = torch.randn(64)
    el = expectile_loss(diff, tau=0.5)
    mse = (diff ** 2).mean()
    assert torch.isclose(el, mse * 0.5, atol=1e-6)


def test_expectile_loss_asymmetry():
    """Positive residuals should get weight tau, negative get (1-tau)."""
    diff_pos = torch.ones(8)
    diff_neg = -torch.ones(8)
    tau = 0.7
    loss_pos = expectile_loss(diff_pos, tau)
    loss_neg = expectile_loss(diff_neg, tau)
    assert torch.isclose(loss_pos, torch.tensor(tau))
    assert torch.isclose(loss_neg, torch.tensor(1.0 - tau))


def test_iql_v_loss_scalar():
    v = torch.zeros(32)
    q = torch.randn(32)
    loss = iql_v_loss(v, q, tau=0.7)
    assert loss.shape == ()
    assert loss.item() >= 0.0


def test_iql_q_loss_zero_for_perfect_q():
    """When Q exactly equals the Bellman target, loss is zero."""
    r = torch.ones(16) * 0.5
    v_next = torch.ones(16) * 2.0
    done = torch.zeros(16, dtype=torch.bool)
    gamma = 0.99
    target = r + gamma * v_next  # 0.5 + 1.98 = 2.48
    loss = iql_q_loss(target.clone(), r, gamma, done, v_next)
    assert loss.item() < 1e-6


def test_iql_q_loss_terminal():
    """Done transitions should not propagate V(s')."""
    r = torch.ones(4) * 1.0
    v_next = torch.ones(4) * 100.0  # large but should be masked
    done = torch.ones(4, dtype=torch.bool)
    q_target = r.clone()  # target = r + 0 = 1.0
    loss = iql_q_loss(q_target, r, gamma=0.99, dones=done, v_next=v_next)
    assert loss.item() < 1e-6


def test_iql_pi_loss_scalar():
    log_probs = torch.log(torch.tensor([0.1, 0.2, 0.7]))
    q = torch.tensor([1.0, 0.5, 0.2])
    v = torch.tensor([0.5, 0.5, 0.5])
    loss = iql_pi_loss(log_probs, q, v, beta=3.0)
    assert loss.shape == ()


def test_iql_pi_loss_weight_clipping():
    """Very large advantages should be clamped to clip value."""
    log_probs = torch.tensor([-1.0])
    q = torch.tensor([1000.0])
    v = torch.tensor([0.0])
    loss_clipped   = iql_pi_loss(log_probs, q, v, beta=1.0, clip=1.0)
    loss_unclipped = iql_pi_loss(log_probs, q, v, beta=1.0, clip=1e9)
    # Clipped loss should be much smaller in magnitude
    assert abs(loss_clipped.item()) < abs(loss_unclipped.item())


def test_awr_weights_unit_at_zero_advantage():
    """No advantage signal -> every weight 1.0, i.e. the loss is plain BC."""
    q = torch.randn(16)
    w = awr_weights(q, q.clone(), beta=0.02)
    assert torch.allclose(w, torch.ones(16))


def test_awr_weights_detached():
    """The weights are a coefficient on the policy loss, never a gradient path
    back into the critic."""
    q = torch.randn(8, requires_grad=True)
    v = torch.randn(8, requires_grad=True)
    assert not awr_weights(q, v, beta=0.02).requires_grad
