"""The definitions the complexity counts elect whom the blocks do, on random voters, so that it counts
what the blocks do; and the complexity charges as it says: a block for what is inside it, a part that
repeats another for its changes, an among= each time."""

from itertools import permutations

import numpy as np
import pytest

from yeelab.build import (Coarse, Conditional, Graded, Highest, Margins, Pairwise, Plurality, Score, ScoreComparisons,
                          SecondRound, Tally, Unbeaten, Voters)
from yeelab.build.blocks import TRIM_TIE_BREAK
from yeelab.build.methods import METHODS, score_ballot
from yeelab.build.voters import ScoredPairwise
from yeelab.score import from_distances

from yeesearch import definitions as defs
from yeesearch.complexity import AMONG, SECOND_VOTE, UNIT, WORD, Part, after, among_count, complexity, pieces

C, N, POINTS = frozenset(range(4)), 40, 300  # candidates, voters of a point, points


def counts(ballot):
    """The totals of a ballot among some of the candidates, as the eliminations count them again."""
    return lambda voters: lambda left: defs.tally([ballot(d, left) for d in voters], left)


def six(voters):
    return [defs.score(d, C, 6, 1.5) for d in voters]


def unbeaten(s, C):
    """Whoever does best in their worst comparison, as minimax elects them, where that one is won."""
    worst = defs.weakest(s, C)
    best = defs.highest(worst, C)
    return {best} if worst[best] > 0 else set()


def beside(first, v):
    """The second round of `first` and the best by the graduated median of all the others."""
    second = defs.highest(defs.graduated(six(v), C), defs.others(first, C))
    return unbeaten(defs.margins(v, C), defs.union(first, second))


DEFINED = {  # the methods by the definitions: the winner, or the set of it
    "fptp": lambda v: defs.highest(counts(defs.plurality)(v)(C), C),
    "borda": lambda v: defs.highest(counts(defs.borda)(v)(C), C),
    "irv": lambda v: defs.eliminate_lowest(counts(defs.plurality)(v), C),
    "nanson": lambda v: defs.eliminate_mean(counts(defs.borda)(v), C),
    "condorcet": lambda v: unbeaten(defs.margins(v, C), C),
    "schulze": lambda v: unbeaten(defs.strongest_paths(defs.margins(v, C), C), C),
    "minimax": lambda v: defs.highest(defs.weakest(defs.margins(v, C), C), C),
    "koth": lambda v: defs.king(defs.margins(v, C), C, defs.highest(counts(defs.plurality)(v)(C), C),
                                counts(defs.plurality)(v)(C)),
    "resistant": lambda v: defs.conditional(defs.threshold(max(defs.weakest(defs.margins(v, C), C).values()) / N, 0.1),
                                            unbeaten(defs.margins(v, C), C),
                                            defs.eliminate_lowest(counts(defs.plurality)(v), C)),
    "dac": lambda v: defs.coalitions(v, C),
    "bucklin": lambda v: defs.bucklin(v, C),
    "score": lambda v: defs.highest(defs.tally(six(v), C), C),
    "mj": lambda v: defs.highest(defs.median(six(v), C), C),
    "gmj": lambda v: defs.highest(defs.graduated(six(v), C), C),
    "gmj_second_round": lambda v: unbeaten(defs.margins(v, C), defs.highest_few(defs.graduated(six(v), C), C, 2)),
    "minimax_gmj_second_round": lambda v: beside(
        defs.highest(defs.weakest(defs.score_comparisons(six(v), C), C), C), v),
    "trimmed": lambda v: defs.highest(defs.trimmed(six(v), C, N // 4), C),
    "coarse_3": lambda v: defs.highest(defs.trimmed([defs.coarse(b, C, 3) for b in six(v)], C, N // 4), C),
    "minimax_score": lambda v: defs.highest(defs.weakest(defs.score_comparisons(six(v), C), C), C),
    "star": lambda v: unbeaten(defs.score_comparisons(six(v), C), defs.highest_few(defs.tally(six(v), C), C, 2)),
    "d20": lambda v: defs.highest(defs.tally([defs.closest(d, C, 2) for d in v], C), C),
    "two_round": lambda v: unbeaten(defs.margins(v, C), defs.highest_few(counts(defs.plurality)(v)(C), C, 2)),
}


@pytest.fixture(scope="module")
def electorates():
    """(the distances of the voters at every point (POINTS, N, C), what the blocks read of them)."""
    rng = np.random.default_rng(0)
    points = rng.random((POINTS, 1, 2)) + 0.25 * rng.normal(size=(POINTS, N, 2))
    candidates = rng.random((POINTS, 1, 4, 2))
    r = np.linalg.norm(points[:, :, None] - candidates, axis=-1)
    rankings = np.array(list(permutations(range(4))))
    order = np.argsort(r, axis=-1)
    probs = (order[:, :, None] == rankings).all(axis=-1).mean(axis=1)
    first = np.eye(4)[order[..., 0]].mean(axis=1)
    pairwise = (r[..., :, None] < r[..., None, :]).mean(axis=1)
    unscored, graded, compared = {}, {}, {}
    for name in DEFINED:
        for need in METHODS[name].needs:
            if isinstance(need, str):
                continue
            of = need if not isinstance(need, Graded | ScoredPairwise) else need.scored
            points_given = from_distances(r, of.levels, of.rule, power=of.power, votes=of.votes)
            if isinstance(need, Graded):
                graded[need] = (points_given[..., None] == np.arange(of.levels)).mean(axis=1)
            elif isinstance(need, ScoredPairwise):
                compared[need] = np.sign(points_given[..., :, None] - points_given[..., None, :]).mean(axis=1)
            else:
                unscored[need] = of.levels - 1 - points_given.mean(axis=1)
    return r, Voters(first=first, pairwise=pairwise, rankings=rankings, probs=probs, unscored=unscored, graded=graded,
                     scored_pairwise=compared)


@pytest.mark.parametrize("name", DEFINED)
def test_the_definitions_elect_as_the_blocks(electorates, name):
    r, voters = electorates
    winner, margin = METHODS[name].evaluate(voters)
    clear = np.flatnonzero(margin > TRIM_TIE_BREAK)  # ties go by the index or the mean in the blocks
    assert len(clear) > POINTS / 4
    for point in clear:
        found = DEFINED[name]([dict(enumerate(map(float, d))) for d in r[point]])
        expected = set() if winner[point] < 0 else {int(winner[point])}
        assert (set(found) if isinstance(found, set | frozenset) else {found}) == expected


def step(levels: int, inner):
    """Where a coarse score and the comparisons of the scores agree, their winner, else `inner`."""
    winner = Highest(Tally(Coarse(Score(6, power=1.5, fixed=True), levels=levels)))
    return Conditional(winner == Unbeaten(ScoreComparisons(score_ballot)), winner, inner)


def test_a_block_costs_what_is_inside_it_and_a_repeated_step_its_changes():
    """What the size of the blocks alone did not see: DAC, one block, is more than FPTP, two; each
    more step of a chain that only changes a number costs a word or two, a different one far more. And
    a Condorcet winner costs what minimax does, alone and as a finalist."""
    assert complexity(METHODS["dac"]) > complexity(METHODS["fptp"])
    last = METHODS["score"]
    one, two, three = step(2, last), step(2, step(3, last)), step(2, step(3, step(6, last)))
    assert 0 < complexity(two) - complexity(one) <= 2 * WORD / UNIT + 0.01
    assert complexity(three) - complexity(two) == pytest.approx(complexity(two) - complexity(one), abs=0.02)
    assert complexity(step(2, step(3, METHODS["irv"]))) - complexity(step(2, last)) > 3 * WORD / UNIT
    condorcet, minimax = Unbeaten(ScoreComparisons(score_ballot)), METHODS["minimax_score"]
    for method in (lambda winner: winner, lambda winner: Unbeaten(Margins(Pairwise()), among=last | winner)):
        assert complexity(method(condorcet)) == complexity(method(minimax))


def test_every_among_is_paid_for_each_time_it_occurs():
    star = METHODS["star"]
    twice = Unbeaten(Margins(Pairwise()), among=star | Highest(Tally(Plurality()), among=star))
    once = Unbeaten(Margins(Pairwise()), among=star | Highest(Tally(Plurality())))
    assert (among_count(METHODS["fptp"]), among_count(star), among_count(once), among_count(twice)) == (0, 1, 2, 4)
    assert complexity(twice) - complexity(once) == pytest.approx(2 * AMONG * WORD / UNIT, abs=0.02)  # as many blocks


def test_a_second_vote_is_paid_for_once():
    """However many second rounds a method has, in all that adds up or shares complexities."""
    two = [Highest(Tally(Plurality()), n=2), Highest(Tally(score_ballot), n=2)]
    rounds, runoffs = (Conditional(METHODS["condorcet"], *map(of, two)) for of in (
        SecondRound, lambda finalists: Unbeaten(Margins(Pairwise()), among=finalists)))
    assert complexity(rounds) - complexity(runoffs) == pytest.approx(SECOND_VOTE, abs=0.02)
    assert sum(pieces(rounds).values()) - sum(pieces(runoffs).values()) == pytest.approx(SECOND_VOTE)
    first, second = (Part.of(SecondRound(finalists)) for finalists in two)
    assert after(second, first) < SECOND_VOTE < after(second, Part.of(runoffs))
