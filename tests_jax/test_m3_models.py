"""M3: the six networks vs torch, the converter, and the distributions."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot_jax.models import convert as C
from tichubot_jax.models import dists as DI
from tichubot_jax.models import nets as N

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "checkpoints" / "ppo_r7_000"
HEADS = ("play", "tichu", "grand", "schupf", "critic", "critic2")


def _inputs(rng, b=6, k=5):
    obs = rng.random((b, 245)).astype(np.float32)
    pst = rng.random((b, 403)).astype(np.float32)
    counts = rng.integers(1, k + 1, size=b)
    seg = np.repeat(np.arange(b), counts).astype(np.int32)
    feats = rng.random((len(seg), 90)).astype(np.float32)
    return obs, pst, feats, seg


def _jax_out(head, p, layout, obs, pst, feats, seg):
    if head == "play":
        z = N.encode_state(p, obs)
        return N.score_packed(p, z, feats, seg, obs.shape[0], layout.normed)
    if head == "schupf":
        return N.schupf_logits(p, obs)
    return N.scalar(p, pst if head == "critic" else obs)


@pytest.mark.parametrize("bundle", ["v2_big", "v2", "tiny"])
def test_fp32_forward_matches_torch(bundle):
    torch = pytest.importorskip("torch")
    from tichubot.rl.models.model_type import BUNDLES as TB, TINY_BUNDLE
    from tichubot_jax.models.nets import SCHUPF_FEATURE_IDX

    types = TINY_BUNDLE if bundle == "tiny" else TB[bundle]
    rng = np.random.default_rng(0)
    obs, pst, feats, seg = _inputs(rng)
    torch.manual_seed(0)
    for head in HEADS:
        net = types[head].build().eval()
        layout = N.BUNDLES[bundle][head]
        p = C.from_state_dict(net.state_dict(), layout)
        got = np.asarray(_jax_out(head, p, layout, obs, pst, feats, seg))
        t = torch.from_numpy
        with torch.no_grad():
            if head == "play":
                want = net(t(obs), t(feats), t(seg).long())
            elif head == "schupf":
                want = net(t(obs[:, SCHUPF_FEATURE_IDX]))
            elif head == "critic":
                want = net(t(pst))
            elif head == "critic2":
                want = net(t(obs))
            else:
                want = net(t(obs)).squeeze(-1)
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-5, err_msg=head)


def test_r7_round_trip_is_bit_exact():
    if not (ROOT / "checkpoints" / "ppo_r7_000_play.pt").exists():
        pytest.skip("no r7 checkpoint")
    params = C.load_stem(R7, "v2_big")
    assert set(params) == {"play", "tichu", "grand", "schupf", "critic"}
    for head, p in params.items():
        raw = C.read_pt(f"{R7}_{head}.pt")
        back = C.to_state_dict(p, N.BUNDLES["v2_big"][head])
        assert list(back) == list(raw)
        for k in raw:
            np.testing.assert_array_equal(back[k], raw[k])


def test_save_stem_loads_in_torch(tmp_path):
    torch = pytest.importorskip("torch")
    p = N.init_bundle(jax.random.key(0), "tiny")
    p = jax.tree.map(np.asarray, p)
    C.save_stem(p, tmp_path / "x", "tiny")
    sd = torch.load(tmp_path / "x_play.pt")
    back = C.from_state_dict(sd, N.BUNDLES["tiny"]["play"])
    for a, b in zip(jax.tree.leaves(back), jax.tree.leaves(p["play"])):
        np.testing.assert_array_equal(a, b)


def test_init_matches_the_torch_layout():
    for bundle in ("v2", "tiny", "v2_tiny"):
        p = N.init_bundle(jax.random.key(1), bundle, critic2=True)
        for head, layout in N.BUNDLES[bundle].items():
            sd = C.to_state_dict(p[head], layout)
            back = C.from_state_dict(sd, layout)
            assert jax.tree.structure(back) == jax.tree.structure(
                jax.tree.map(np.asarray, p[head]))


def test_bf16_is_close_to_fp32():
    p = N.init_bundle(jax.random.key(2), "v2")["play"]
    rng = np.random.default_rng(3)
    obs, _, feats, seg = _inputs(rng, b=32, k=12)
    out = {}
    for cd in (jnp.float32, jnp.bfloat16):
        z = N.encode_state(p, obs, cd)
        out[cd] = N.score_packed(p, z, feats, seg, 32, True, cd)
    lp32 = DI.segment_logsoftmax(out[jnp.float32], seg, 32)
    lp16 = DI.segment_logsoftmax(out[jnp.bfloat16], seg, 32)
    tv = 0.5 * jax.ops.segment_sum(jnp.abs(jnp.exp(lp32) - jnp.exp(lp16)), seg, 32)
    assert float(tv.mean()) < 0.01


# ----------------------------------------------------------- distributions

def test_play_dist_sample_and_rescore_agree():
    rng = np.random.default_rng(4)
    counts = np.array([3, 1, 5, 2])
    seg = np.concatenate([np.repeat(np.arange(4), counts), [4, 4]]).astype(np.int32)
    offsets = (np.cumsum(counts) - counts).astype(np.int32)
    logits = jnp.asarray(rng.normal(size=len(seg)).astype(np.float32))
    taken, logp = DI.play_sample(jax.random.key(0), logits, seg, offsets, 4)
    assert (np.asarray(taken) < counts).all() and (np.asarray(taken) >= 0).all()
    lp2, ent = DI.play_rescore(logits, seg, offsets, taken, 4)
    np.testing.assert_allclose(np.asarray(lp2), np.asarray(logp), rtol=1e-6)
    assert float(ent[1]) == 0.0 and float(lp2[1]) == 0.0
    g, _ = DI.play_sample(None, logits, seg, offsets, 4, greedy=True)
    for r in range(4):
        block = np.asarray(logits)[offsets[r]:offsets[r] + counts[r]]
        assert int(g[r]) == int(np.argmax(block))


def test_play_dist_gradient_is_finite_with_empty_rows():
    seg = jnp.asarray([0, 0, 2, 2, 3], jnp.int32)      # row 1 empty, last is padding
    offsets = jnp.asarray([0, 2, 2], jnp.int32)
    taken = jnp.asarray([1, 0, 0], jnp.int32)

    def f(x):
        lp, ent = DI.play_rescore(x, seg, offsets, taken, 3)
        return (lp * jnp.asarray([1.0, 0.0, 1.0])).sum() + ent.sum()

    g = jax.grad(f)(jnp.asarray([0.1, 0.4, -0.3, 2.0, 0.0]))
    assert np.isfinite(np.asarray(g)).all()


def test_schupf_logp_is_the_exact_ordered_triple():
    rng = np.random.default_rng(5)
    hand = np.zeros((1, 56), bool)
    hand[0, :5] = True
    logits = jnp.asarray(rng.normal(size=(1, 168)).astype(np.float32))
    picks, logp = DI.schupf_sample(jax.random.key(1), logits, hand)
    p = np.asarray(picks)[0]
    assert len(set(p.tolist())) == 3 and all(hand[0, c] for c in p)
    lp2, _ = DI.schupf_rescore(logits, hand, picks)
    np.testing.assert_allclose(float(lp2[0]), float(logp[0]), rtol=1e-6)
    # brute force: sum over all ordered triples is 1
    tot = 0.0
    for a in range(5):
        for b in range(5):
            for c in range(5):
                if len({a, b, c}) == 3:
                    tot += float(np.exp(DI.schupf_rescore(
                        logits, hand, jnp.asarray([[a, b, c]], jnp.int32))[0][0]))
    assert abs(tot - 1.0) < 1e-5


def test_binary_dist():
    logits = jnp.asarray([-2.0, 0.0, 3.0])
    taken, logp = DI.binary_sample(jax.random.key(0), logits)
    np.testing.assert_allclose(np.asarray(logp), np.asarray(DI.binary_logp(logits, taken)))
    np.testing.assert_allclose(float(DI.binary_entropy(jnp.asarray(0.0))), np.log(2), rtol=1e-6)


def test_distributions_and_their_gradients_match_torch():
    torch = pytest.importorskip("torch")
    from tichubot.rl.bc import segment_logsumexp, taken_offsets
    from tichubot.rl.models.schupfen import schupf_dist

    rng = np.random.default_rng(6)
    # schupf: three masked categoricals over a 14-card hand
    hand = np.zeros((8, 56), bool)
    for r in range(8):
        hand[r, rng.choice(56, 14, replace=False)] = True
    logits = rng.normal(size=(8, 168)).astype(np.float32)
    picks = np.stack([rng.choice(np.flatnonzero(h), 3, replace=False) for h in hand]).astype(np.int32)
    lt = torch.tensor(logits, requires_grad=True)
    states = torch.zeros(8, 146)
    states[:, :56] = torch.from_numpy(hand).float()
    _, lp_t, ent_t = schupf_dist(lt, states, torch.from_numpy(picks).long())
    (lp_t.sum() + 0.3 * ent_t.sum()).backward()

    def f(x):
        lp, ent = DI.schupf_rescore(x, hand, picks)
        return lp.sum() + 0.3 * ent.sum(), (lp, ent)

    g, (lp, ent) = jax.grad(f, has_aux=True)(jnp.asarray(logits))
    np.testing.assert_allclose(np.asarray(lp), lp_t.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ent), ent_t.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g), lt.grad.numpy(), rtol=1e-4, atol=1e-6)

    # play: segment softmax over packed candidates
    counts = np.array([4, 1, 7, 2])
    seg = np.repeat(np.arange(4), counts).astype(np.int32)
    offsets = (np.cumsum(counts) - counts).astype(np.int32)
    taken = np.array([2, 0, 6, 1], np.int32)
    x = rng.normal(size=len(seg)).astype(np.float32)
    xt = torch.tensor(x, requires_grad=True)
    st = torch.from_numpy(seg).long()
    lp_all = xt - segment_logsumexp(xt, st, 4)[st]
    lp_t = lp_all[taken_offsets(torch.from_numpy(counts), torch.from_numpy(taken).long())]
    ent_t = -torch.zeros(4).index_add_(0, st, lp_all.exp() * lp_all)
    (lp_t.sum() + 0.3 * ent_t.sum()).backward()

    def h(x):
        lp, ent = DI.play_rescore(x, seg, offsets, taken, 4)
        return lp.sum() + 0.3 * ent.sum(), (lp, ent)

    g, (lp, ent) = jax.grad(h, has_aux=True)(jnp.asarray(x))
    np.testing.assert_allclose(np.asarray(lp), lp_t.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ent), ent_t.detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(g), xt.grad.numpy(), rtol=1e-4, atol=1e-6)

    # binary
    z = rng.normal(size=6).astype(np.float32)
    t = (rng.random(6) < 0.5).astype(np.float32)
    d = torch.distributions.Bernoulli(logits=torch.from_numpy(z))
    np.testing.assert_allclose(np.asarray(DI.binary_logp(jnp.asarray(z), jnp.asarray(t))),
                               d.log_prob(torch.from_numpy(t)).numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(DI.binary_entropy(jnp.asarray(z))),
                               d.entropy().numpy(), rtol=1e-5, atol=1e-6)
