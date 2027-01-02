"""S, SJ, B and BJ (yeesearch.distinct), against voters counted one by one."""

import numpy as np
import pytest

from yeelab import score
from yeelab.build.methods import METHODS, score_ballot
from yeelab.margin import regions, shares

from yeesearch.configs import Config
from yeesearch.distinct import measure, summary
from yeesearch.evaluate import SCENARIOS, Scorer

CONFIG = Config("four", ((0.6, 0.35), (0.25, 0.4), (0.5, 0.5), (0.3, 0.7)), 0.2)
SIZE = 6


def test_the_gain_is_that_of_voters_counted_one_by_one():
    """Of the mean score, where no one buries: every kind of voter in every rectangle of the voter grid."""
    table = shares.ballots(CONFIG.array, CONFIG.model, 6, score.DISTINCT, power=score_ballot.power, by_order=True)
    lines, mass = shares._voter_grid(CONFIG.model, regions.grid(SIZE, CONFIG.model.pixels)[1])
    digits = 5 - (table.codes[:, None] >> score.BITS * np.arange(8) & score.MASK)
    distinct, today = digits[:, :4], digits[:, 4:]
    row, column = np.divmod(np.repeat(np.arange(len(table.start) - 1), np.diff(table.start)), table.shape[1])
    middle = (lines[1:] + lines[:-1]) / 2
    away = np.hypot(middle[row, None] - CONFIG.array[:, 0], middle[column, None] - CONFIG.array[:, 1])
    tied = np.array([len(set(ballot)) < 4 for ballot in today.tolist()])
    scorer, sums = Scorer(CONFIG, SIZE), np.zeros(5)
    for i, j in np.argwhere(scorer.core):
        voters = table.weights * mass[i][row] * mass[j][column] * scorer.weight[i, j]
        before = (voters @ today).argmax()
        for c in range(4):
            mine = table.orders & score.MASK == c
            after = (voters @ np.where(mine[:, None], distinct, today)).argmax()
            far, share = (voters * (mine & tied)) @ away, voters @ (mine & tied)
            sums += (far[before] - far[after], share * (far[after] < far[before]), share * (far[after] > far[before]),
                     far.mean() - far.min(), share)
    found = measure(CONFIG, [METHODS["score"]], SIZE)[0, :, SCENARIOS.index("sincere")]
    assert found == pytest.approx(sums[:3] / sums[[3, 4, 4]]) and found[0] != 0


def test_only_equal_scores_count():
    """With two candidates there are none, so nothing is measured; a method that reads no
    score never changes its winner; one on another score ballot is an error."""
    assert np.isnan(measure(Config("two", ((0.3, 0.4), (0.7, 0.5)), 0.2), [METHODS["score"]], SIZE)).all()
    assert (measure(CONFIG, [METHODS["borda"]], SIZE) == 0).all()
    with pytest.raises(ValueError, match="only methods on"):
        measure(CONFIG, [METHODS["d21"]], SIZE)
    with pytest.raises(ValueError, match="second round"):
        measure(CONFIG, [METHODS["gmj_second_round"]], SIZE)


def test_summary_trims_the_gain_but_not_how_often():
    found = np.zeros((20, 3, len(SCENARIOS)))
    found[:, 0], found[0, 0], found[:, 1], found[0, 2] = 0.01, 5.0, 0.04, 0.1
    assert [summary(found)[key] for key in ("S", "SJ", "B", "BJ")] == pytest.approx([10, 10, 3, 3])
