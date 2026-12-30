"""R4-26. Separate duplicated chain states from genuine discrete mass."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtri

import mc_civil as mc

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "tests" / "fixtures" / "subsim_pairs.csv").open(encoding="utf-8", newline="") as stream:
    PAIRS = list(csv.DictReader(stream))


def _margin(u):
    return 2.5 - u.sum(axis=1) / math.sqrt(u.shape[1])


def _second_level(seed, d):
    # Replay the original first transition, keeping every state, including rejections.
    # The iid first cutoff is unique. No rank adjustment is needed to generate this cloud.
    rng = np.random.default_rng(seed)
    initial = rng.standard_normal((1000, d))
    idx = np.argsort(_margin(initial))[:100]
    state = initial[idx].copy()
    cutoff = _margin(state)[-1]
    cloud = [state.copy()]
    for _ in range(9):
        y = state + rng.standard_normal(state.shape)
        ratio = np.exp((state**2 - y**2) / 2)
        y = np.where(rng.random(state.shape) <= ratio, y, state)
        state = np.where((_margin(y) <= cutoff)[:, None], y, state)
        cloud.append(state.copy())
    return np.concatenate(cloud, axis=0)


@pytest.mark.parametrize("d", [1, 3])
def test_paired_continuous_fixtures(d):
    rows = [row for row in PAIRS if int(row["dim"]) == d]
    assert sorted(int(row["seed"]) for row in rows) == [0, 1, 2, 7, 42, 20260620]
    changed = []
    for row in rows:
        s = int(row["seed"])
        g = _margin(_second_level(s, d))
        cutoff = np.partition(g, 99)[99]
        old_count = int(np.count_nonzero(g <= cutoff))
        assert json.loads(row["old_counts"]) == [100, old_count]
        if old_count > 100:
            changed.append(s)
            identical = _second_level(s, d)[g == cutoff]
            assert len(identical) > 1 and len(np.unique(identical, axis=0)) == 1
        assert (old_count > 100) == (row["changed"] == "True")
        variables = [mc.RandomVar(str(j), "normal", 0, std=1.) for j in range(d)]
        trial = mc.run_subset_simulation(_margin, variables, n_level=1000, p0=.1, seed=s)
        levels = trial["levels"]
        assert trial["converged"] and len(levels) == 3
        assert [h["n_fail"] for h in levels[:-1]] == [100, 100]
        assert all(h["p_cond"] == .1 for h in levels[:-1])
        assert trial["n_eval"] == int(row["old_cost"]) == int(row["new_cost"])
        np.testing.assert_allclose(trial["pf"], .1**2 * levels[-1]["n_fail"] / 1000, rtol=1e-12)
        observed = [trial["pf"], trial["cov_approx"]]
        np.testing.assert_allclose(observed, [float(row["new_pf"]), float(row["new_cov"])], rtol=1e-12, atol=1e-13)
        if old_count == 100:
            np.testing.assert_allclose(observed, [float(row["old_pf"]), float(row["old_cov"])], rtol=1e-12, atol=1e-13)
    assert changed == ([1, 2, 42] if d == 1 else [42])


@pytest.mark.parametrize("states", [2, 3])
def test_distinct_states_on_an_atom(states):
    def event(x):
        z = x[:, 0]
        middle = np.where(z > ndtri(.96), 1., 2.) if states == 3 else 1.
        return np.where(z > ndtri(.99), -1., middle)

    variables = [mc.RandomVar("U", "normal", 0., std=1.)]
    for seed in (33, 180, 270):
        x = np.random.default_rng(seed).standard_normal((1000, 1))
        g = event(x)
        threshold = np.partition(g, 99)[99]
        assert len(np.unique(x[g == threshold])) > 100
        run = mc.run_subset_simulation(event, variables, n_level=1000, seed=seed)
        assert run["converged"] and run["levels"][0]["threshold"] == threshold
        assert all(a["n_fail"] == 100 and a["p_cond"] == .1 for a in run["levels"][:-1])
        assert run["pf"] == pytest.approx(math.prod(h["p_cond"] for h in run["levels"]))

