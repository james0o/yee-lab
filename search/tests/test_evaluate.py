import math

import numpy as np
import pytest

from yeelab.build.methods import METHODS
from yeelab.margin import regions
from yeelab.margin.metrics import extended_agreement
from yeelab.voting import CYCLE

from yeesearch.configs import SETS, Config, random_configs, web_configs
from yeesearch.evaluate import (BURYING, NEEDS, NODE_COST, SCENARIOS, SHARES, Batch, Memo, Prepared, Scorer, errors, objective,
                                restricted, scenarios)

CONFIG = Config("five", ((0.6, 0.35), (0.25, 0.4), (0.35, 0.3), (0.5, 0.5), (0.3, 0.7)), 0.2)


@pytest.fixture(scope="module")
def prepared():
    return Prepared.of(CONFIG, 12)


def test_relative_error_is_that_of_the_web_ui():
    """Its square, on the same grid at the geometric medians; a cycle loses what the farthest candidate does."""
    scorer, (keep, points) = Scorer(CONFIG, 20), regions.geometric_grid(CONFIG.model, 20)
    winner = (regions.nearest(CONFIG.array, points)[0] + 1) % 5
    winner[:6] = np.linalg.norm(points[:6, :, None] - CONFIG.array, axis=-1).argmax(axis=-1)
    every = np.zeros(scorer.chance.shape, dtype=int)
    every[np.ix_(keep, keep)] = winner
    expected = (extended_agreement(CONFIG.array, points, winner, CONFIG.deviation)[0]["relative"] / 100) ** 2
    assert scorer.relative(every) == pytest.approx(expected)
    winner[:6] = CYCLE
    every[np.ix_(keep, keep)] = winner
    assert scorer.relative(every) == pytest.approx(expected)


@pytest.mark.parametrize("name", ["fptp", "irv", "star", "mj", "koth", "smj_two"])
def test_cached_voters_give_the_winners_of_their_own(prepared, name):
    """A method on the cached voters, cut down to the shares it reads, elects what it
    elects on voters computed for it alone, in every scenario, also the second time, from
    what the score ballots remember (MemoGrid)."""
    first, second = prepared.winners(METHODS[name]), prepared.winners(METHODS[name])
    for k, (share, _) in enumerate(SHARES):
        for scenario, variant in scenarios(METHODS[name], share).items():
            assert variant.needs <= NEEDS
            own = regions.winners(variant, CONFIG.array, CONFIG.model, 12)[1]
            np.testing.assert_array_equal(first[scenario][k], own)
            np.testing.assert_array_equal(second[scenario][k], own)


def test_methods_beyond_the_cache_are_evaluated_on_their_own(prepared):
    method = METHODS["d21"]
    assert not method.needs <= NEEDS
    (found,) = Batch([prepared]).winners(method)
    for scenario, variant in scenarios(method, SHARES[0][0]).items():
        np.testing.assert_array_equal(found[scenario][0], regions.winners(variant, CONFIG.array, CONFIG.model, 12)[1])


def test_restricted_voters_keep_only_what_is_needed(prepared):
    voters = restricted(prepared.voters, METHODS["fptp"].needs)
    assert voters.first is not None and voters.pairwise is None and voters.probs is None
    assert voters.unscored is None and voters.ballots is None and voters.cells is None


def test_objective_weighs_the_scenarios(prepared):
    """J = a quarter of both camps burying and the rest of the answered tactics, the mean over the
    random share of burying voters, without the best and the worst configuration of 20, +
    NODE_COST size; burial does not change FPTP, whose first choices stay."""
    at, weights = np.array(SHARES).T
    assert (weights @ at, weights @ at**2 - (weights @ at) ** 2) == pytest.approx((BURYING[0], BURYING[1] ** 2))
    found = errors(METHODS["fptp"], [prepared, prepared])
    assert all(found[name] == pytest.approx(found["sincere"]) for name in SCENARIOS)
    each = [errors(METHODS["star"], [prepared], ((share, 1.0),))["both_score"][0] for share in at]
    assert errors(METHODS["star"], [prepared])["both_score"][0] == pytest.approx(weights @ each) and each[0] < each[1]
    result = objective(METHODS["fptp"], {"sincere": [0.1, 0.3], "both_first": [0.2, 0.4], "both_score": [0.4, 0.6],
                                         "answered": [0.0, 0.2], "unanswered": [0.5, 0.5]})
    assert [result[key] for key in ("sincere", "both", "answered", "size")] == pytest.approx([0.2, 0.4, 0.1, 2.09])
    assert result["J"] == pytest.approx(0.4 / 4 + 0.1 * 3 / 4 + 2.09 * NODE_COST)
    trimmed = objective(METHODS["fptp"], {name: [0.1] * 18 + [0.9, 0.0] for name in SCENARIOS})
    assert trimmed["sincere"] == pytest.approx(0.1)


def test_sets_do_not_share_configurations():
    names = {name: {(c.candidates, c.deviation) for c in make()} for name, make in SETS.items()}
    assert not names["train"] & names["validation"] and not names["train"] & names["test"]
    assert not names["validation"] & names["test"]
    web = {(c.candidates, c.deviation) for c in web_configs()}
    assert names["train"] - web <= names["wide"] and not names["wide"] & (names["validation"] | names["test"] | web)
    assert len(SETS["train"]()) == 20 and len(SETS["wide"]()) == 58  # those with a candidate near a wall left out


def test_random_candidates_are_apart():
    for config in random_configs(7, 30):
        gaps = np.linalg.norm(config.array[:, None] - config.array[None], axis=-1)
        assert gaps[np.triu_indices(config.n_candidates, 1)].min() >= 0.08
        assert math.isclose(config.deviation, 0.1) or config.deviation in (0.2, 0.3)


def test_a_batch_elects_what_the_burials_do():
    """The winners of a Batch, from the states of the voters in rows of points, those of
    configurations of as many candidates together, are those of the blocks of each
    scenario run by Burial on each configuration alone."""
    configs = [CONFIG, Config("four", ((0.3, 0.3), (0.7, 0.35), (0.5, 0.7), (0.45, 0.4)), 0.2),
               Config("other five", ((0.2, 0.6), (0.7, 0.7), (0.5, 0.45), (0.6, 0.3), (0.35, 0.3)), 0.3)]
    prepared = [Prepared.of(config, 8) for config in configs]
    batch = Batch(prepared)
    assert sorted(len(group.members) for group in batch.groups) == [1, 2]
    moved = dict.fromkeys(SCENARIOS, 0)
    for name in ("fptp", "irv", "dac", "koth", "star", "mj", "nanson", "search_6", "search_8", "gmj_second_round",
                 "minimax_gmj_second_round"):
        for p, found in zip(prepared, batch.winners(METHODS[name], memo=Memo())):
            alone = p.winners(METHODS[name])
            for scenario in SCENARIOS:
                np.testing.assert_array_equal(found[scenario], alone[scenario], err_msg=f"{name} {p.config.name}")
                moved[scenario] += (found[scenario] != found["sincere"]).sum()
    assert 0 < moved["answered"] < min(moved["both_first"], moved["both_score"], moved["unanswered"])
