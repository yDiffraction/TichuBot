"""IQL loss functions.

References:
  Kostrikov et al., "Offline Reinforcement Learning with Implicit Q-Learning" (2021)
  https://arxiv.org/abs/2110.06169

IQL loss decomposition:
  L_V  = E[l_tau(Q_target(s,a) - V(s))]           (expectile regression)
  L_Q  = E[(r + gamma(1-done)V(s') - Q(s,a))^2]
  L_pi = E[-log pi(a|s) * exp((Q(s,a) - V(s)) / beta)]  (AWR policy extraction)

Every Q here is evaluated at the *dataset* action.  Nothing in IQL queries the
critic at an action the behaviour policy did not play, which is what keeps it
from chasing extrapolation error — see the note in :mod:`tichubot.rl.iql`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """Asymmetric L2 (expectile) loss.

    l_tau(u) = |tau - 1{u < 0}| * u^2

    Args:
        diff: Q_target - V, shape (B,)
        tau:  expectile level in (0.5, 1.0)
    Returns:
        scalar mean loss
    """
    weight = torch.where(diff >= 0, tau, 1.0 - tau)
    return (weight * diff.pow(2)).mean()


def iql_v_loss(
    v_pred: torch.Tensor,
    q_target: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Value-function expectile loss.

    tau is the whole policy-improvement knob: at 0.5 this is plain L2 and V
    becomes E[Q] = V^pi_beta, so the extracted policy is the behaviour policy
    and IQL does nothing.  Above 0.5 V leans toward the better actions in the
    data and the advantage starts to carry signal.

    Args:
        v_pred:   V(s),  shape (B,)
        q_target: Q_target(s,a), shape (B,)
        tau:      expectile level
    Returns:
        scalar
    """
    return expectile_loss(q_target.detach() - v_pred, tau)


def iql_q_loss(
    q_pred: torch.Tensor,
    rewards: torch.Tensor,
    gamma: float,
    dones: torch.Tensor,
    v_next: torch.Tensor,
) -> torch.Tensor:
    """Bellman residual Q-loss.

    target = r + gamma(1-done)*V(s')

    Args:
        q_pred:  Q(s,a),  shape (B,)
        rewards: r,        shape (B,)
        gamma:   discount factor
        dones:   done flag, shape (B,) bool or float
        v_next:  V(s'),   shape (B,)
    Returns:
        scalar
    """
    done_f = dones.float()
    target = rewards + gamma * (1.0 - done_f) * v_next.detach()
    return F.mse_loss(q_pred, target.detach())


def awr_weights(
    q_pred: torch.Tensor,
    v_pred: torch.Tensor,
    beta: float,
    clip: float = 100.0,
) -> torch.Tensor:
    """w(s,a) = clip(exp((Q(s,a) - V(s)) / beta), 0, clip), detached.

    beta has to be read off the *measured* advantage scale, not copied from a
    paper: the rewards are divided by 800 in preprocessing, so advantages here
    live around 1e-2 and a beta of 3.0 would make every weight 1.0 — i.e. plain
    behavioural cloning.  ``tichubot.rl.iql scale`` prints the distribution.
    """
    advantage = (q_pred - v_pred).detach()
    return advantage.div(beta).exp().clamp(max=clip)


def iql_pi_loss(
    log_probs_taken: torch.Tensor,
    q_pred: torch.Tensor,
    v_pred: torch.Tensor,
    beta: float,
    clip: float = 100.0,
) -> torch.Tensor:
    """AWR (advantage-weighted regression) policy loss.

    L_pi = -E[w(s,a) * log pi(a|s)]

    The policy trained on the packed-candidate scorer does not build an explicit
    ``log_probs_taken`` vector — it folds the same weights into
    :func:`tichubot.rl.bc.segment_cross_entropy` instead.  This form is kept for
    the reference implementation and the tests.

    Args:
        log_probs_taken: log pi(taken_action | s), shape (B,)
        q_pred:   Q(s,a), shape (B,)
        v_pred:   V(s),   shape (B,)
        beta:     AWR temperature
        clip:     max weight
    Returns:
        scalar
    """
    return -(awr_weights(q_pred, v_pred, beta, clip) * log_probs_taken).mean()
