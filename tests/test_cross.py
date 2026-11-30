import numpy as np

from ppo.cross import at_return


def rows(rets, ents):
    return [{"episodic_return": r, "entropy": e} for r, e in zip(rets, ents)]


def test_at_return_reads_entropy_at_the_crossing():
    flat = rows([5.0] * 30, [1.0] * 30)
    assert at_return([flat], 4)[0] == 1.0


def test_at_return_is_nan_when_never_reached():
    low = rows([1.0] * 30, [1.5] * 30)
    assert np.isnan(at_return([low], 4)[0])


def test_at_return_waits_for_the_smoothed_return():
    # one lucky spike is not enough, the average has to get there
    spike = rows([0.0] * 20 + [50.0] + [0.0] * 20, [1.5] * 41)
    assert np.isnan(at_return([spike], 4)[0])
    slow = rows([0.0] * 20 + [10.0] * 20, [2.0] * 20 + [1.0] * 20)
    assert 1.0 < at_return([slow], 4)[0] < 2.0
