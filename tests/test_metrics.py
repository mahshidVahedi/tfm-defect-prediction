import numpy as np
from sdp.metrics import popt, recall_at_effort

# three classes: A (50 LOC, defective), B (500, defective), C (450, clean)
Y = np.array([1, 1, 0])
LOC = np.array([50, 500, 450])


def test_popt_worked_example():
    # model order A, C, B gives areas 0.6125 vs optimal 0.8375 and worst 0.1625
    assert np.isclose(popt(Y, LOC, np.array([0.2, 0.3, 0.5])), 2 / 3)


def test_popt_ranks_by_density_not_probability():
    # B has the highest probability, but 0.3/50 > 0.9/500, so A comes first: optimal order
    assert np.isclose(popt(Y, LOC, np.array([0.3, 0.9, 0.2])), 1.0)


def test_popt_bounds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    loc = rng.integers(1, 500, 200)
    density = y / loc
    assert np.isclose(popt(y, loc, density * loc), 1.0)
    assert np.isclose(popt(y, loc, -density * loc), 0.0)


def test_popt_undefined_for_single_class():
    assert np.isnan(popt(np.ones(3), LOC, np.array([0.1, 0.2, 0.3])))


def test_recall_at_20_percent():
    # 20% of 1000 LOC = 200 lines: only A (50 LOC) fits, which is 1 of 2 defective classes
    assert np.isclose(recall_at_effort(Y, LOC, np.array([0.2, 0.3, 0.5])), 0.5)