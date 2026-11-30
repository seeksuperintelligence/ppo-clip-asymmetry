import torch

from ppo import make_agent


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
