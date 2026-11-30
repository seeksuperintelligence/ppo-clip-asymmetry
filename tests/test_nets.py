import torch

from ppo import make_agent
from ppo.core import policy_kl, pull_back


def test_split_nets_share_nothing():
    # take a step on the value alone, the policy must not move at all
    agent = make_agent((4, 10, 10), 6, split=True)
    obs = torch.rand(8, 4, 10, 10)
    before, value = agent.logits_and_value(obs)
    value.sum().backward()
    with torch.no_grad():
        for p in agent.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
    after, _ = agent.logits_and_value(obs)
    assert torch.equal(before, after)


def test_shared_net_does_move():
    # same step on the old shared net does move the policy, that is the problem
    agent = make_agent((4, 10, 10), 6)
    obs = torch.rand(8, 4, 10, 10)
    before, value = agent.logits_and_value(obs)
    value.sum().backward()
    with torch.no_grad():
        for p in agent.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
    after, _ = agent.logits_and_value(obs)
    assert not torch.equal(before, after)


def _moved_actor(scale):
    torch.manual_seed(0)
    actor = make_agent((4,), 3).actor
    obs = torch.randn(256, 4)
    old = [p.detach().clone() for p in actor.parameters()]
    old_logits = actor(obs).detach()
    with torch.no_grad():
        for p in actor.parameters():
            p += scale * torch.randn_like(p)
    new = [p.detach().clone() for p in actor.parameters()]
    return actor, old, new, obs, old_logits


def test_pull_back_lands_on_the_target():
    actor, old, new, obs, old_logits = _moved_actor(0.3)
    assert policy_kl(old_logits, actor(obs)) > 0.01
    a = pull_back(actor, old, obs, old_logits, 0.01)
    assert 0 < a < 1
    assert abs(policy_kl(old_logits, actor(obs)) - 0.01) < 1e-4
    # still on the same line, just closer
    for p, o, n in zip(actor.parameters(), old, new):
        assert torch.allclose(p, o + a * (n - o), atol=1e-6)


def test_pull_back_leaves_small_steps_alone():
    actor, old, new, obs, old_logits = _moved_actor(1e-4)
    assert pull_back(actor, old, obs, old_logits, 0.01) == 1.0
    for p, n in zip(actor.parameters(), new):
        assert torch.equal(p, n)
