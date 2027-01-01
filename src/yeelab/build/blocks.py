"""The blocks voting methods are built from, like in Scratch but as constructors:

    Highest(Tally(BordaCount()))                    Borda count
    Eliminate(Tally(Plurality()), how="min")        instant runoff
    Unbeaten(StrongestPaths(Margins(Pairwise())))   Schulze

Every block has one type of output:

    Ballot           Plurality(), AntiPlurality(),      points one voter gives a candidate
                     BordaCount(),
                     Score(levels, power=...), ScoreAvg(levels), ScoreDH(levels, delta=...),
                     ScoreHybrid(levels, delta=...), ScoreCluster(levels, mu=..., kappa=...),
                     Coarse(Score(6, fixed=True), levels=...),
                     D21(max_positive=..., max_negative=..., negative_after=..., power=...),
                     D21(max_positive=..., max_negative=..., ordinal=True),
                     Mix(first, second, share=...)
    CandidateTotals  Tally(ballot), Weakest(diffs),     a total of each candidate at a point
                     Tally(ballot, statistic="median"), Tally(ballot, trim=...),
                     Tally(ballot, trim=..., side="low"),
                     Tally(ballot, statistic="median", quantile=...),
                     Tally(ballot, statistic="graduated")
    PairShares       Pairwise()                         share of the voters ranking c above e
    PairDiffs        Margins(shares),                   how strongly c beats e (antisymmetric)
                     StrongestPaths(diffs), ScoreComparisons(Score(...))
    Winner           Highest(totals, n=...), Bucklin(), the candidates chosen and the
                     Highest(totals, among=winner),     margin at every point;
                     Eliminate(totals, how=..., until=...),  a method chooses one, its
                     DescendingCoalitions(),
                     Unbeaten(diffs, among=...),
                     Unbeaten(diffs, against=winner, order=totals),
                     Smith(diffs, majority=...),
                     SecondRound(two finalists),
                     Conditional(condition, when_true, when_false), Undecided(), first | second,
                     Others(winner)
    Measure          Top(totals), Lead(totals),         a number from 0 to 1 at every point
                     Dominance(diffs)
    Condition        winner == winner, winner != winner,  true or false at every point,
                     measure > t, measure < t,          for Conditional
                     condition & condition, condition | condition,
                     CoarseTrim(coarse).has_winner(method)

A ranked ballot gives weight(k, C) points to the candidate at position k (0 = closest)
of C; both count only the remaining candidates, and a higher total is better. A score
ballot gives a score from 0 to levels - 1 (yeelab.score), which depends on how far the
candidates are and not only on their order: the top score to the closest candidate, 0 to
the farthest, and to the others, for Score(levels, power=...), by where their distance
is between the two, its part of the way to the power `power` (1: in proportion to it);
ScoreAvg(levels) likewise, with the mean distance in the middle of
the scale; ScoreDH(levels, delta=...) shares the steps from the top score to 0 out among
the gaps between neighbours in the order of distance, each to the gap with the largest
gap / (its steps + delta), D'Hondt's rule at delta = 1; ScoreHybrid(levels, delta=...)
does that for the candidates closer than halfway, on the upper half of the scale, and
Score's for the others, on the lower half; ScoreCluster(levels, mu=..., kappa=...)
gives Score's scores unless that splits a cluster of candidates at nearly the same
distance, at a cost of mu, kappa setting how far a cluster must stand apart.
Coarse(ballot, levels=...) is a fixed Score(6) ballot counted in `levels` groups of
its scores, levels 2, 3, 4 or 6. With two levels each is an approval ballot.
D21(max_positive=..., max_negative=..., negative_after=...,
power=...) is Janeček's D21, plus votes, minus votes and none, from Score's ballots of
three and two levels: at most max_positive plus votes to the closest candidates, at most
max_negative minus votes to the farthest, and a minus vote only after negative_after plus
votes; with ordinal=True always to the max_positive closest and the max_negative
farthest, by the order alone. Its total is the mean score as a part of the top score, counted down
from 1: a voter who does not give a candidate the top score takes off what is missing.
Mix(first, second, share=s) is two kinds of voters: s of them mark `second`, the others
`first`.
Each ballot also knows the cheapest formula for its mean over the voters (Ballot.tally),
from the shares in voters.Voters. Tally averages them over the voters of a point.
Tally(ballot, statistic="median") takes a score ballot's majority judgment instead
(judgment.py): the highest median score is ahead, and a tie goes by Balinski and
Laraki's tie-break, for the voters of a point as a distribution, not n ballots. Its
totals are the candidates in that order, the first 0 and each next one lower by the gap
of its place, so that Highest(Tally(ballot, statistic="median")) is majority judgment.
Tally(ballot, statistic="graduated") is the graduated majority judgment: the same medians,
and a tie goes by how far up its median score a candidate's median lies, the voters who
give it that score spread evenly over it.
Tally(ballot, trim=t) takes a score ballot's trimmed mean: the mean score of the voters
left when t percent of them are taken off each end, in the order of the score they give
the candidate; trim=0 is the mean, and towards 50 it nears the median score (without
majority judgment's tie-break, which statistic="median" is). Its totals are those of the
mean, -1 to 0, a statistic between Score and majority judgment.

A diff s[c, e] = -s[e, c] says that c beats e where it is positive. PairDiffs are
transitive (PairDiffs.transitive) if the candidates that beat each other cannot form a
cycle: Margins are not, StrongestPaths are.

ScoreComparisons(Score(...), tie_weight=w) compares the cardinal scores on each ballot.
When a voter gives a pair equal scores, their ordinal preference counts by `w`: 0 is the
STAR runoff, 1 is ordinary pairwise ranking. The default is 0.

Unbeaten(diffs) elects the candidate no one beats. Unbeaten(diffs, against=winner,
order=totals) only asks that of the winner of `against`, the king: if someone beats it,
the highest `order` total among those who do wins instead. King of the hill is

    Unbeaten(Margins(Pairwise()), against=fptp, order=Tally(Plurality()))

Eliminate drops the lowest total (how="min"), every total at most the mean ("mean"),
or all but the highest ("all", in one round) until `until` candidates are left;
Highest(totals, n) is Eliminate(totals, how="all", until=n). Unbeaten(diffs,
among=finalists) is a runoff among the candidates `finalists` chooses: the one who
beats the others wins, and a tied duel on Margins or ScoreComparisons is a draw, no
one. A tie is exact, so it is only ever on a border, where the margin is 0. STAR is

    Unbeaten(ScoreComparisons(ballot), among=Highest(Tally(ballot), n=2))

the finalist more voters score higher. first | second (Union) chooses the candidates either one does: the winners of two
methods as the finalists of a runoff. Highest(totals, among=finalists) is the highest
total among them, a Tally counted again among them. Smith(diffs) chooses the Smith set,
the smallest set of candidates who each beat every candidate outside it; Smith//IRV is

    Eliminate(Tally(Plurality()), how="min", among=Smith(Margins(Pairwise())))

With majority=0.55 a candidate beats another only with 55% of the voters, and the set
grows to the candidates who are not beaten so. Others(winner) chooses all candidates but
those `winner` does: the best by a second count beside the winner of a first one is

    first | Highest(totals, among=Others(first))

SecondRound(finalists) is a second round of voting, not a count of the first one's ballots:
the voters come again and rank the two finalists, sincerely whatever they did in the first
round, as between two no one gains by voting otherwise.

Conditional(condition, when_true, when_false) chooses by a Condition: two winners
compared, winner == winner, or a Measure against a threshold t from 0 to 1. Top(totals)
is the highest total and Lead(totals) its lead over the second, of a Tally of the mean,
normalised by its ballot to 0 to 1 (Ballot.bounds: Borda over C - 1, a score ballot
plus 1), so that a threshold means the same for any ballot and number of candidates:

    Conditional(Top(Tally(Plurality())) > 0.55, fptp, two_round)

is FPTP where someone has 55 % of the first choices, else the two-round system. & and |
combine conditions.

CoarseTrim(coarse).has_winner(method) is true where some trim from 0 to (but not
including) 50 elects the same winner as method. The trim sweep is exact over the
piecewise trimmed-mean totals and its condition can be used by Conditional.

DescendingCoalitions() is descending acquiescing coalitions (DAC): every set of
candidates scores the share of the voters who rank all of it above all others, and from
the highest score down each set makes the candidates outside it ineligible, unless
that would leave no one; the last one eligible wins.

A Winner chooses candidates (select): a mask (..., C) and a margin, >= 0, continuous in
the shares and 0 wherever the choice changes, since margin/regions.py draws the borders
as its zero set. Each decision a block takes has a gap, 0 where the decision flips, and
the margin is the smallest gap of all of them. A voting method chooses one candidate
(seats == 1), and evaluate() gives its (winner, margin); where no one is chosen, in a
cycle or a draw, the winner is voting.CYCLE.

The methods where some of the voters vote strategically (Bullet, Burial, Compromise)
are blocks of strategic.py: they change the voters, so these blocks read the bullet
ballots (Voters.bullet) of an elimination and the moved score comparisons
(Voters.compared) where there are any.

Blocks are frozen dataclasses, so equal blocks are equal methods and hash alike, and
repr(block) is the expression that builds it: eval(repr(block)) == block.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Literal

import numpy as np
from numba import njit

from yeelab.build.judgment import graduated_totals, majority_totals
from yeelab.build.rounds import drop_below_mean, drop_lowest
from yeelab.build.voters import FIRST, PAIRWISE, PROFILE, Graded, Scored, ScoredPairwise, Share, Voters
from yeelab.score import AVG, CLUSTER, COARSE, DELTA, DHONDT, FINE, HYBRID, KAPPA, MU, POWER, RANGE, VOTES
from yeelab.score import D21 as D21_RULE, D21_ORDINAL
from yeelab.voting import CYCLE, descending_coalitions, draw, irv_rounds, remaining_choices

Result = tuple[np.ndarray, np.ndarray]  # (winner, margin) or (chosen, margin) at every point
HOW = ("min", "mean", "all")  # what Eliminate drops each round
STATISTICS = ("mean", "median", "graduated")  # what Tally takes of the points the voters give
SIDES = ("both", "low")  # the ends of the voters a trim takes off
# the weight of the mean in a trimmed mean, its tie-break: two candidates with the same
# median and no threshold inside the trim tie exactly, over whole areas, without it
TRIM_TIE_BREAK = 1e-3


class Block:
    """Any block; `kind` names its type of output in error messages."""

    kind = "a block"


def _expect(block: Block, value, expected: type, name: str):
    """TypeError unless value is an `expected`, e.g. "Highest expects CandidateTotals,
    got a Ballot: BordaCount()"."""
    if isinstance(value, expected):
        return
    if isinstance(value, Block):
        got = f"{value.kind}: {value!r}"
    elif isinstance(value, type) and issubclass(value, Block):
        got = f"the class {value.__name__}; call it: {value.__name__}()"
    else:
        got = f"{type(value).__name__} {value!r}"
    raise TypeError(f"{type(block).__name__} expects {name}, got {got}")


def _top_two(totals: np.ndarray) -> Result:
    """Highest total (winner; ties: the lowest index) and its lead over the second."""
    top = np.partition(totals, -2, axis=-1)
    return totals.argmax(axis=-1), top[..., -1] - top[..., -2]


def _trimmed(grades: np.ndarray, trim: float, alive: np.ndarray | None,
             tie_break: float = TRIM_TIE_BREAK, low: bool = False) -> np.ndarray:
    """The trimmed means of the shares grades (..., C, levels) of each score, (..., C),
    as Score.tally: the mean part of the top score minus 1, -1 for the candidates not
    marked in alive. With a = trim / 100 and F(k) the part of c's voters giving at most
    k, a voter's score is the number of thresholds k = 0 ... levels - 2 it is above, so
    the mean of the middle 1 - 2a of the voters is that of each threshold,

        1 - sum_k clip(F(k) - a, 0, 1 - 2a) / ((1 - 2a) (levels - 1)),

    continuous in the shares. Where every F(k) of two candidates is outside the trim,
    below a or above 1 - a, both are their median score and tie, at every point around:
    so TRIM_TIE_BREAK of the total is the mean, 1 - sum_k F(k) / (levels - 1), and a tie
    goes by it. F is summed from the bottom, so that the few voters of the lower tail stay
    exact, and the lead of the few who do not give the top score is kept. With tie_break
    0 the totals are the trimmed means alone, and those ties exact (Drawn).

    With `low` the voters are taken off the lower end only (Tally(..., side="low")): the
    mean of the 1 - a of the voters who give the candidate the most,

        1 - sum_k clip(F(k) - a, 0, 1 - a) / ((1 - a) (levels - 1))."""
    a = trim / 100
    at_most = _at_most(grades)
    if low:  # only the lowest a of the voters go: the mean of the 1 - a above them
        trimmed = np.clip(at_most - a, 0.0, 1 - a) / (1 - a)
    else:
        trimmed = np.clip(at_most - a, 0.0, 1 - 2 * a) / (1 - 2 * a)
    if tie_break:
        trimmed = (1 - tie_break) * trimmed + tie_break * at_most
    missing = trimmed.sum(axis=-1) / (grades.shape[-1] - 1)
    return -missing if alive is None else np.where(alive, -missing, -1.0)


def _at_most(grades: np.ndarray) -> np.ndarray:
    """F (..., C, levels - 1) of the shares grades (..., C, levels): F[..., c, k] the part
    of c's voters giving at most k."""
    return np.cumsum(grades[..., :-1], axis=-1) / grades.sum(axis=-1, keepdims=True)


def _off_diagonal(diffs: np.ndarray, fill: float) -> np.ndarray:
    """diffs (..., C, C) with the diagonal, a candidate against itself, replaced by fill
    (inf or -inf), so that min and max are over the other candidates only."""
    return np.where(np.eye(diffs.shape[-1], dtype=bool), fill, diffs)


def _strengths(diffs: np.ndarray) -> np.ndarray:
    """p (..., C, C) for diffs s (..., C, C): p[c, e] is the strength of the strongest
    path from c to e over the diffs max(s, 0), the largest, over the paths, of the
    smallest diff along it (Floyd-Warshall)."""
    p = np.maximum(diffs, 0.0)
    through = np.empty_like(p)
    for k in range(p.shape[-1]):  # in place: row and column k do not change in step k (p[k, k] = 0)
        np.minimum(p[..., :, k, None], p[..., None, k, :], out=through)
        np.maximum(p, through, out=p)
    return p


def _paths(diffs: np.ndarray) -> np.ndarray:
    """p - p^T for diffs s (..., C, C), with p the strengths of the strongest paths
    (_strengths)."""
    p = _strengths(diffs)
    return p - np.swapaxes(p, -1, -2)


def _smith(diffs: np.ndarray, by: float = 0.0) -> Result:
    """(chosen (..., C), margin) of Smith for diffs s (..., C, C), where c beats e if
    s[c, e] > by (see there)."""
    n = diffs.shape[-1]
    reach = diffs >= -by  # e does not beat c, c itself too: s[c, c] = 0
    for k in range(n):  # in place, as in _strengths: row and column k do not change in step k
        reach |= reach[..., :, k, None] & reach[..., None, k, :]
    smith = reach.all(axis=-1)
    across = smith[..., :, None] & ~smith[..., None, :]
    margin = np.where(across, diffs - by, np.inf).min(axis=(-2, -1))
    several = smith.sum(axis=-1) > 1  # the paths inside, only where there are two or more
    if several.any():
        inside = smith[several][..., :, None] & smith[several][..., None, :] & ~np.eye(n, dtype=bool)
        strengths = _strengths(_off_diagonal(diffs[several] + by, 0.0))
        margin[several] = np.minimum(margin[several], np.where(inside, strengths, np.inf).min(axis=(-2, -1)))
    return smith, margin


def _unbeaten(diffs: np.ndarray, transitive: bool, running: np.ndarray | None = None) -> Result:
    """Winner and margin of Unbeaten for diffs s (..., C, C) (see there), among the
    candidates marked in running (..., C), all for None."""
    n = diffs.shape[-1]
    if running is None:
        beaten = _off_diagonal(diffs, -np.inf).max(axis=-2)  # [..., e] = max_{f != e} s[f, e]
    else:  # only the running f count, and only the running e can win
        beaten = np.full(running.shape, -np.inf, dtype=diffs.dtype)
        for f in range(n):  # faster than a max over the short axis -2
            into = np.where(running[..., f, None], diffs[..., f, :], -np.inf)
            into[..., f] = -np.inf
            np.maximum(beaten, into, out=beaten)
        beaten = np.where(running, beaten, np.inf)
    winner = beaten.argmin(axis=-1)
    others = np.where(np.arange(n) == winner[..., None], np.inf, np.maximum(beaten, 0.0))
    margin = others.min(axis=-1)
    if not transitive:
        best = beaten.min(axis=-1)  # the winner's: negative if it beats everyone
        margin = np.minimum(margin, np.abs(best))
        winner = np.where(best < 0, winner, CYCLE)
    if running is not None:  # no one runs: no one wins (margin inf, the runners' own decides)
        winner = np.where(running.any(axis=-1), winner, CYCLE)
    return winner, margin


def _challenged(diffs: np.ndarray, king: np.ndarray, margin: np.ndarray, totals: np.ndarray) -> Result:
    """Winner and margin of Unbeaten with `against` (see there) for diffs s (..., C, C):
    the king and its margin (...), CYCLE where there is none, and the totals (..., C)
    that order its challengers."""
    cycle = king == CYCLE
    seat = np.where(cycle, 0, king)  # any candidate in a cycle: the result is replaced below
    to_king = np.take_along_axis(diffs, seat[..., None, None], axis=-1)[..., 0]  # [..., c] = s[c, king]
    is_king = np.arange(diffs.shape[-1]) == seat[..., None]
    flip = np.where(is_king, np.inf, np.abs(to_king)).min(axis=-1)
    challenger = to_king > 0  # never the king: s[king, king] = 0
    # the others get -inf, but an unchallenged king inf: it wins, and the lead is inf
    # with fewer than two challengers (never -inf - -inf)
    unchallenged = is_king & ~challenger.any(axis=-1, keepdims=True)
    winner, lead = _top_two(np.where(challenger, totals, np.where(unchallenged, np.inf, -np.inf)))
    gap = np.minimum(margin, np.minimum(flip, lead))
    return np.where(cycle, CYCLE, winner), np.where(cycle, margin, gap)

# ---------------------------------------------------------------- Ballot


class Ballot(Block):
    """Points one voter gives each candidate: by its position among the remaining ones
    (a ranked ballot, which has a weight), or by its distance (a score ballot)."""

    kind = "a Ballot"
    needs: frozenset[Share]            # shares tally() reads for all candidates
    needs_remaining: frozenset[Share]  # ... for the remaining ones of an elimination

    def weight(self, k: int, n: int) -> float:
        """Points for the candidate at position k (0 = closest) of n remaining candidates;
        only ranked ballots have one."""
        raise NotImplementedError

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        """Mean points of each candidate over the voters of every point, (..., C): for a
        ranked ballot the sum over rankings of their share times weight(position among
        the remaining, number remaining). alive (..., C) marks the remaining candidates
        of every point, None all of them; the others get 0 (-1 on a score ballot,
        which counts down from 1: Score.tally)."""
        raise NotImplementedError

    def bounds(self, n: int) -> tuple[float, float]:
        """The lowest and the highest total tally() gives a candidate of n: Top and
        Lead normalise the totals to 0 to 1 by them."""
        raise NotImplementedError

    def eliminate(self, voters: Voters, how: str) -> Result | None:
        """Eliminate(Tally(self), how) down to one by a formula of the ballot's own, or
        None to tally the remaining candidates again in every round."""
        return None

    @property
    def needs_graded(self) -> frozenset[Share]:
        """The shares grades() reads, for the median (Tally(self, statistic="median")):
        only a score ballot has scores to take the median of."""
        raise TypeError(f'Tally with statistic="median" expects a score ballot, got {self.kind}: {self!r}')

    def grades(self, voters: Voters) -> np.ndarray:
        """g[..., c, k] = share of the voters of every point who give c the score k,
        (..., C, levels): the majority grade and its tie-break come from them
        (judgment.py). A voter marks the ballot once, among all candidates."""
        raise NotImplementedError


@dataclass(frozen=True)
class Plurality(Ballot):
    """One point for the first choice among the remaining candidates."""

    needs = frozenset({FIRST})
    needs_remaining = frozenset({PROFILE})

    def weight(self, k: int, n: int) -> float:
        return 1 if k == 0 else 0

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        """The first-choice shares, or, among the remaining candidates, the shares of the
        rankings whose first remaining candidate each one is. A bullet ballot
        (Voters.bullet) counts for its first choice while it remains, and then equally
        for every remaining candidate, which it ranks all equal."""
        if alive is None:
            return voters.first
        votes = remaining_choices(voters.rankings, voters.probs, alive)  # compiled (voting.py)
        if voters.bullet is None:
            return votes
        out = np.where(alive, 0.0, voters.bullet).sum(axis=-1, keepdims=True)
        split = out / np.maximum(alive.sum(axis=-1, keepdims=True), 1)
        return votes + np.where(alive, voters.bullet + split, 0.0)

    def bounds(self, n: int) -> tuple[float, float]:
        """A share of the voters."""
        return 0.0, 1.0

    def eliminate(self, voters: Voters, how: str) -> Result | None:
        """Instant runoff (how="min") by the compiled rounds of voting.irv_rounds, which
        move only the ballots of the eliminated candidate."""
        return irv_rounds(voters.rankings, voters.probs, voters.bullet) if how == "min" else None


@dataclass(frozen=True)
class AntiPlurality(Ballot):
    """One point for each ballot that does not rank the candidate last.

    For a bullet ballot, only its first choice gets a point: the other candidates are tied
    for last.
    """

    needs = needs_remaining = frozenset({PROFILE})

    def weight(self, k: int, n: int) -> float:
        return 1 if k < n - 1 else 0

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        """The share of voters not ranking each remaining candidate last."""
        rankings, probs = voters.rankings, voters.probs
        n_ballots, n = rankings.shape
        if alive is None:
            alive = np.ones((*probs.shape[:-1], n), dtype=bool)
        last_votes = remaining_choices(rankings, probs, alive, last=True)  # compiled (voting.py)
        totals = probs.sum(axis=-1, keepdims=True) - last_votes
        if voters.bullet is not None:
            bullet = np.where(alive, voters.bullet, 0.0)
            bullet = np.where(alive.sum(axis=-1, keepdims=True) > 1, bullet, 0.0)
            totals = totals + bullet
        return np.where(alive, totals, 0.0)

    def bounds(self, n: int) -> tuple[float, float]:
        """A share of the voters."""
        return 0.0, 1.0


@dataclass(frozen=True)
class BordaCount(Ballot):
    """n - 1 - k points for position k: one per remaining candidate ranked below."""

    needs = needs_remaining = frozenset({PAIRWISE})

    def weight(self, k: int, n: int) -> float:
        return n - 1 - k

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        """sum over the remaining e of d[c, e]: a ballot gives c one point per remaining
        candidate below it, and the mean of that count is the sum of P(c above e)."""
        d = voters.pairwise
        if alive is None:
            return d.sum(axis=-1)
        weights = alive.astype(d.dtype)
        return np.einsum("...ce,...e->...c", d, weights) * weights

    def bounds(self, n: int) -> tuple[float, float]:
        """From no point to a point for each of the n - 1 others."""
        return 0.0, float(max(n - 1, 1))


@dataclass(frozen=True)
class Score(Ballot):
    """A score from 0 to levels - 1 for every candidate (yeelab.score): the top score for
    the closest, 0 for the farthest, and for the others the score by where their
    distance is between those two: its part of the way to the power `power`, rounded to
    a whole score. power = 1, the default score.POWER, is in proportion to the distance;
    above 1 the voter keeps the top scores for the candidates near the closest.

    The total is the mean score as a part of the top score, counted down from 1.
    Score(2) is an approval ballot: the voter approves the candidates beyond
    2^(-1 / power) of the way from the farthest to the closest, halfway for power = 1.
    The other score ballots, subclasses of this one, have no power. fixed keeps the
    number of categories fixed in the UI while leaving power adjustable."""

    levels: int
    power: float = field(default=POWER, kw_only=True)
    fixed: bool = field(default=False, kw_only=True)
    rule = RANGE  # of the ballot (yeelab.score); not a field

    def __post_init__(self):
        if isinstance(self.levels, bool) or not isinstance(self.levels, int) or self.levels < 2:
            raise ValueError(f"{type(self).__name__} levels must be a whole number of at least 2, "
                             f"got {self.levels!r}")
        power = self.power
        if isinstance(power, bool) or not isinstance(power, int | float) or not 0 < power < np.inf:
            raise ValueError(f"{type(self).__name__} power must be a number above 0, got {power!r}")
        if not isinstance(self.fixed, bool):
            raise TypeError(f"{type(self).__name__} fixed must be a bool, got {self.fixed!r}")
        if self.rule not in (RANGE, D21_RULE, COARSE) and power != POWER:  # as for any keyword the block does not take
            raise TypeError(f"{type(self).__name__} has no power; only Score, D21 and Coarse have")

    @property
    def scored(self) -> Scored:
        """Its shares in Voters.unscored."""
        return Scored(self.levels, self.rule, power=self.power)

    @property
    def needs(self) -> frozenset[Share]:
        return frozenset({self.scored})

    needs_remaining = needs

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        """The mean part of the top score the voters give each candidate, minus 1:
        minus the part they do not give it (Voters.unscored). That keeps the lead
        between two candidates that nearly all voters give the top score; the order and
        the leads are those of the mean scores themselves. A voter marks the ballot
        once, among all candidates, so the remaining candidates of an elimination keep
        their totals; the others get -1, as if no one gave them a point."""
        totals = -voters.unscored[self.scored]
        return totals if alive is None else np.where(alive, totals, -1.0)

    def bounds(self, n: int) -> tuple[float, float]:
        """From 0 (-1) to the top score (0) of every voter."""
        return -1.0, 0.0

    @property
    def needs_graded(self) -> frozenset[Share]:
        return frozenset({Graded(self.scored)})

    def grades(self, voters: Voters) -> np.ndarray:
        """The share of the voters who give each candidate each score (Voters.graded)."""
        return voters.graded[Graded(self.scored)]

    def __repr__(self):
        power = f", power={self.power!r}" if self.power != POWER else ""
        fixed = ", fixed=True" if self.fixed else ""
        return f"{type(self).__name__}({self.levels}{power}{fixed})"


@dataclass(frozen=True, repr=False)  # the repr of Score, with this name
class ScoreAvg(Score):
    """A score from 0 to levels - 1 for every candidate (yeelab.score): the top score for
    the closest, 0 for the farthest, and the middle of the scale for a candidate at the
    mean distance to all candidates; in between, the score in proportion to where the
    distance is between those, rounded to a whole score. Score is this with the middle
    halfway between the closest and the farthest.

    The total is that of Score. ScoreAvg(2) is an approval ballot: the voter approves
    the candidates closer than the mean distance, the best ballot of a voter who knows
    nothing of how the others vote (Weber)."""

    rule = AVG


@dataclass(frozen=True, repr=False)
class ScoreDH(Score):
    """A score from 0 to levels - 1 for every candidate (yeelab.score): the top score for
    the closest, 0 for the farthest, and the levels - 1 steps between them shared out
    among the gaps between neighbours in the order of distance, each step to the gap
    with the largest gap / (its steps + delta). delta = 1 is D'Hondt, which favours the
    large gaps, and 1/2 Sainte-Laguë, which favours neither; the default, score.DELTA, is
    between them. A candidate gets the steps of the gaps below it, so candidates at nearly
    the same distance share a score at any number of levels: with more levels than
    candidates it is not Borda.

    The total is that of Score. ScoreDH(2) is an approval ballot for any delta: the one
    step goes to the largest gap, and the voter approves the candidates above it."""

    delta: float = field(default=DELTA, kw_only=True)
    rule = DHONDT

    def __post_init__(self):
        super().__post_init__()
        delta = self.delta
        if isinstance(delta, bool) or not isinstance(delta, int | float) or not 0 < delta < np.inf:
            raise ValueError(f"{type(self).__name__} delta must be a number above 0, got {delta!r}")

    @property
    def scored(self) -> Scored:
        return Scored(self.levels, self.rule, self.delta)

    def __repr__(self):
        return f"{type(self).__name__}({self.levels}, delta={self.delta!r})"


@dataclass(frozen=True, repr=False)  # the fields and repr of ScoreDH, with this name
class ScoreHybrid(ScoreDH):
    """A score from 0 to levels - 1 for every candidate (yeelab.score): ScoreDH for the
    candidates closer than halfway between the closest and the farthest, and Score for
    the others, each on its own half of the scale. The upper ceil((levels - 1) / 2) steps
    are shared out as by ScoreDH among the gaps between the closer candidates and the gap
    from the last of them to halfway; the farther candidates get the lower
    floor((levels - 1) / 2) in proportion to where their distance is between halfway and
    the farthest. Every closer candidate gets a score at least that of every farther one.

    The total is that of Score. ScoreHybrid(2) is an approval ballot for any delta: the
    voter approves the candidates above the largest gap among those closer than halfway,
    the gap to halfway included."""

    rule = HYBRID


@dataclass(frozen=True, repr=False)
class ScoreCluster(Score):
    """A score from 0 to levels - 1 for every candidate (yeelab.score): the top score for
    the closest, 0 for the farthest, and to the others the scores closest to those of
    Score, never less for a closer candidate, with a cost for each pair of neighbours in
    the order of distance that get different scores although they are less than a step
    apart and form a cluster: a run of candidates much closer to each other than to the
    candidates around them. So a tight cluster keeps one score with few levels, and is
    graded like Score with many. mu is the cost of a split, 0 for Score's ballot; a run of
    candidates is a cluster when its gaps are less than 1 / kappa of the gaps around it.
    The defaults are score.MU and score.KAPPA.

    The total is that of Score. ScoreCluster(2) is an approval ballot: the voter approves
    the candidates Score(2) approves, unless that cut splits a cluster and another gap
    costs less."""

    mu: float = field(default=MU, kw_only=True)
    kappa: float = field(default=KAPPA, kw_only=True)
    rule = CLUSTER

    def __post_init__(self):
        super().__post_init__()
        mu, kappa = self.mu, self.kappa
        if isinstance(mu, bool) or not isinstance(mu, int | float) or not 0 <= mu < np.inf:
            raise ValueError(f"{type(self).__name__} mu must be a number of 0 or more, got {mu!r}")
        if isinstance(kappa, bool) or not isinstance(kappa, int | float) or not 0 < kappa < np.inf:
            raise ValueError(f"{type(self).__name__} kappa must be a number above 0, got {kappa!r}")

    @property
    def scored(self) -> Scored:
        return Scored(self.levels, self.rule, mu=self.mu, kappa=self.kappa)

    def __repr__(self):
        return f"{type(self).__name__}({self.levels}, mu={self.mu!r}, kappa={self.kappa!r})"


@dataclass(frozen=True, repr=False, init=False)
class Coarse(Score):
    """A fixed Score(6) ballot grouped into fewer scores using score.COARSE.

    The ballot must be an explicit Score(6, fixed=True). Coarse scores are
    floor(score * levels / 6); for example, four levels map scores 0..5 to
    0, 0, 1, 2, 2, 3. The voter marks the six-score ballot once; only the
    count is coarser.
    """

    fixed: bool = field(default=True, init=False)
    rule = COARSE

    def __init__(self, ballot: Score, *, levels: int):
        if type(ballot) is not Score or ballot.levels != FINE or not ballot.fixed:
            raise TypeError("Coarse expects a fixed Score(6) ballot, "
                            f"got {type(ballot).__name__} {ballot!r}")
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "power", ballot.power)
        object.__setattr__(self, "fixed", True)
        self.__post_init__()

    def __post_init__(self):
        super().__post_init__()
        if self.levels not in (2, 3, 4, 6):
            raise ValueError(f"Coarse levels must be one of 2, 3, 4 or 6, got {self.levels!r}")

    def __repr__(self):
        ballot = Score(FINE, power=self.power, fixed=True)
        return f"Coarse({ballot!r}, levels={self.levels})"


@dataclass(frozen=True, repr=False)
class D21(Score):
    """Janeček's D21 (yeelab.score): at most max_positive plus votes and max_negative
    minus votes, and a minus vote only after negative_after plus votes or more. The voter
    marks Score(3)'s ballot at the power `power`: a plus vote to the candidates it gives
    the top score, the closest first, and a minus vote to those it gives 0, the farthest
    first. If that gives no minus vote, and Score(2) approves more candidates, at most
    max_positive, the voter marks that instead, with a minus vote, on the same terms, to
    the candidates it does not approve. Without minus votes the ballot is Score(2) of at
    most max_positive candidates: D21(max_positive=1, max_negative=0) is FPTP. The
    defaults are score.VOTES: 2 plus votes and 1 minus vote, after 2 plus votes
    (negative_after=None is 2); without minus votes negative_after does not count.

    ordinal=True gives the votes by the order of distance alone: a plus vote to the
    max_positive closest candidates and a minus vote to the max_negative farthest of the
    others, every voter all of them (score.D21_ORDINAL). negative_after and the power do
    not apply to it, and a block that sets them with ordinal=True is refused.
    D21(max_positive=2, max_negative=0, ordinal=True) votes for the two closest; with three
    candidates it is AntiPlurality, and D21(max_positive=1, max_negative=1, ordinal=True)
    is Borda.

    A plus vote is the score 2, none 1 and a minus vote 0, of 3 levels, or without minus
    votes a plus vote 1 and none 0, of 2: levels follows from max_negative, and the UI's
    categories slider does not change it (fixed). The total is that of Score, so the
    candidate with the most plus votes less minus votes is ahead."""

    levels: int = field(default=3, init=False)
    fixed: bool = field(default=True, init=False)
    max_positive: int = field(default=VOTES[0], kw_only=True)
    max_negative: int = field(default=VOTES[1], kw_only=True)
    negative_after: int | None = field(default=None, kw_only=True)
    ordinal: bool = field(default=False, kw_only=True)
    rule = D21_RULE

    def __post_init__(self):
        for name, least in (("max_positive", 1), ("max_negative", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"D21 {name} must be a whole number of at least {least}, got {value!r}")
        if not isinstance(self.ordinal, bool):
            raise TypeError(f"D21 ordinal must be a bool, got {self.ordinal!r}")
        after = self.negative_after
        if self.ordinal:
            if after is not None:
                raise ValueError("D21 with ordinal=True has no negative_after: every voter gives all "
                                 "max_positive plus votes")
            if self.power != POWER:  # as for any keyword the block does not take
                raise TypeError("D21 with ordinal=True has no power: it reads the order of distance alone")
        else:
            default = after is None
            after = VOTES[2] if default else after
            if (isinstance(after, bool) or not isinstance(after, int) or after < 0
                    or (self.max_negative and after > self.max_positive)):
                raise ValueError(f"D21 negative_after must be a whole number of 0 or more, and with minus votes "
                                 f"at most max_positive ({self.max_positive}), got {after!r}"
                                 + (" (the default)" if default else ""))
            object.__setattr__(self, "negative_after", after)
        object.__setattr__(self, "levels", 3 if self.max_negative else 2)
        super().__post_init__()

    @property
    def votes(self) -> tuple[int, int, int]:
        """(max_positive, max_negative, negative_after), as score.VOTES; negative_after is
        0 with ordinal=True."""
        return self.max_positive, self.max_negative, 0 if self.ordinal else self.negative_after

    @property
    def scored(self) -> Scored:
        return Scored(self.levels, D21_ORDINAL if self.ordinal else self.rule, power=self.power, votes=self.votes)

    def __repr__(self):
        votes = "ordinal=True" if self.ordinal else f"negative_after={self.negative_after!r}"
        power = f", power={self.power!r}" if self.power != POWER else ""
        return (f"{type(self).__name__}(max_positive={self.max_positive!r}, max_negative={self.max_negative!r}, "
                f"{votes}{power})")


@dataclass(frozen=True)
class Mix(Ballot):
    """Two kinds of voters: `share` of the voters of every point mark `second`, the
    others `first`. The tally is that mix of the two tallies, which is linear in the
    voters; share=0 is `first` and share=1 is `second`, and a ballot no one marks is
    not tallied (nor are its shares needed). The points of the two ballots are added up,
    so they must be on one scale, as those of two score ballots are:

        Mix(ScoreDH(2), ScoreAvg(2), share=0.25)

    is a quarter of the voters approving the candidates closer than their mean distance
    and three quarters those above their largest gap."""

    first: Ballot
    second: Ballot
    share: float

    def __post_init__(self):
        _expect(self, self.first, Ballot, "a Ballot")
        _expect(self, self.second, Ballot, "a Ballot")
        if not 0 <= self.share <= 1:
            raise ValueError(f"Mix share must be between 0 and 1, got {self.share!r}")

    @property
    def marked(self) -> tuple[Ballot, ...]:
        """The ballots some of the voters mark."""
        if self.share == 0:
            return (self.first,)
        if self.share == 1:
            return (self.second,)
        return (self.first, self.second)

    @property
    def needs(self) -> frozenset[Share]:
        return frozenset().union(*(ballot.needs for ballot in self.marked))

    @property
    def needs_remaining(self) -> frozenset[Share]:
        return frozenset().union(*(ballot.needs_remaining for ballot in self.marked))

    def tally(self, voters: Voters, alive: np.ndarray | None) -> np.ndarray:
        tallies = [ballot.tally(voters, alive) for ballot in self.marked]
        if len(tallies) == 1:
            return tallies[0]
        return (1 - self.share) * tallies[0] + self.share * tallies[1]

    def bounds(self, n: int) -> tuple[float, float]:
        """The same mix of the bounds of the two ballots: the lowest and the highest
        totals are those of a candidate both kinds of voters give the least, or the
        most."""
        bounds = [ballot.bounds(n) for ballot in self.marked]
        if len(bounds) == 1:
            return bounds[0]
        (low, high), (second_low, second_high) = bounds
        return (1 - self.share) * low + self.share * second_low, (1 - self.share) * high + self.share * second_high

    @property
    def needs_graded(self) -> frozenset[Share]:
        """Those of both ballots, which must have the same scores: the voters of a point
        are the mix of their two kinds, with one scale of grades."""
        needs = frozenset().union(*(ballot.needs_graded for ballot in self.marked))
        if len({share.scored.levels for share in needs}) > 1:
            raise ValueError(f"the median of {self!r} needs ballots with the same number of levels")
        return needs

    def grades(self, voters: Voters) -> np.ndarray:
        grades = [ballot.grades(voters) for ballot in self.marked]
        if len(grades) == 1:
            return grades[0]
        return (1 - self.share) * grades[0] + self.share * grades[1]

    def __repr__(self):
        return f"Mix({self.first!r}, {self.second!r}, share={self.share!r})"

# ---------------------------------------------------------------- PairShares


class PairShares(Block):
    """For every pair of candidates, the share of the voters who rank one above the other."""

    kind = "PairShares"
    needs: frozenset[Share]

    def evaluate(self, voters: Voters) -> np.ndarray:
        """d (..., C, C): d[c, e] = share ranking c above e, d[c, c] = 0."""
        raise NotImplementedError


@dataclass(frozen=True)
class Pairwise(PairShares):
    """The pairwise shares of the voters, as they are."""

    needs = frozenset({PAIRWISE})

    def evaluate(self, voters: Voters) -> np.ndarray:
        return voters.pairwise

# ---------------------------------------------------------------- PairDiffs


class PairDiffs(Block):
    """How strongly each candidate beats each other one: s[c, e] = -s[e, c], and c beats
    e where s[c, e] > 0. `transitive` is True if the diffs cannot form a cycle, c beating
    e beating f and f beating c, which is what Unbeaten needs to elect someone always."""

    kind = "PairDiffs"
    needs: frozenset[Share]
    transitive: bool

    def evaluate(self, voters: Voters) -> np.ndarray:
        """s (..., C, C), s[c, c] = 0."""
        raise NotImplementedError

    def unbeaten(self, voters: Voters) -> Result | None:
        """Unbeaten(self) by a formula of the diffs' own, or None to decide on evaluate()."""
        return None


@dataclass(frozen=True)
class ScoreComparisons(PairDiffs):
    """Score-ballot preferences; `tie_weight` weights ordinal preferences on equal scores."""

    ballot: Score
    tie_weight: float = 0.0
    transitive = False

    def __post_init__(self):
        _expect(self, self.ballot, Score, "a Score ballot")
        if (isinstance(self.tie_weight, bool) or not isinstance(self.tie_weight, int | float)
                or not np.isfinite(self.tie_weight) or not 0 <= self.tie_weight <= 1):
            raise ValueError(f"Score comparison tie weight must be between 0 and 1, got {self.tie_weight!r}")

    @property
    def needs(self) -> frozenset[Share]:
        return frozenset({ScoredPairwise(self.ballot.scored, self.tie_weight)})

    def evaluate(self, voters: Voters) -> np.ndarray:
        return voters.compared(ScoredPairwise(self.ballot.scored, self.tie_weight))

    def __repr__(self):
        tie_weight = f", tie_weight={self.tie_weight!r}" if self.tie_weight != 0 else ""
        return f"ScoreComparisons({self.ballot!r}{tie_weight})"


@dataclass(frozen=True)
class Margins(PairDiffs):
    """d - d^T: how much more of the voters rank c above e than e above c. Not transitive,
    the majorities can go round in a cycle."""

    shares: PairShares
    transitive = False

    def __post_init__(self):
        _expect(self, self.shares, PairShares, "PairShares")

    @property
    def needs(self) -> frozenset[Share]:
        return self.shares.needs

    def evaluate(self, voters: Voters) -> np.ndarray:
        d = self.shares.evaluate(voters)
        return d - np.swapaxes(d, -1, -2)

    def __repr__(self):
        return f"Margins({self.shares!r})"


@dataclass(frozen=True)
class StrongestPaths(PairDiffs):
    """p - p^T, where p[c, e] is the strength of the strongest path from c to e over the
    diffs that say a candidate beats another (see _paths). Transitive: c beats e where
    p[c, e] > p[e, c], and that relation has no cycles.

    A candidate c who beats everyone directly is unbeaten on the paths as well: p[c, e] >=
    s[c, e] > 0, and no diff leads into c, so p[e, c] = 0. Unbeaten(self) therefore only
    computes the paths where there is no such candidate."""

    diffs: PairDiffs
    transitive = True

    def __post_init__(self):
        _expect(self, self.diffs, PairDiffs, "PairDiffs")

    @property
    def needs(self) -> frozenset[Share]:
        return self.diffs.needs

    def evaluate(self, voters: Voters) -> np.ndarray:
        return _paths(self.diffs.evaluate(voters))

    def unbeaten(self, voters: Voters) -> Result:
        """Unbeaten(self), with the paths only at the points where no candidate beats
        everyone directly. Elsewhere that candidate wins, with the margin of the diffs
        themselves: positive, at most the margin on the paths, and 0 on the border of
        that region."""
        s = self.diffs.evaluate(voters)
        winner, margin = _unbeaten(s, transitive=False)
        cycle = winner == CYCLE
        if cycle.any():
            winner[cycle], margin[cycle] = _unbeaten(_paths(s[cycle]), transitive=True)
        return winner, margin

    def __repr__(self):
        return f"StrongestPaths({self.diffs!r})"

# ---------------------------------------------------------------- CandidateTotals


class CandidateTotals(Block):
    """A total for each candidate at every point, higher is better."""

    kind = "CandidateTotals"
    needs: frozenset[Share]

    def evaluate(self, voters: Voters) -> np.ndarray:
        """CandidateTotals (..., C)."""
        raise NotImplementedError


@dataclass(frozen=True)
class Tally(CandidateTotals):
    """The points of the ballot over the voters of every point: by default their mean
    (Ballot.tally). With statistic="median" a score ballot's majority judgment
    (judgment.py): the highest median score is ahead, and a tie of medians goes by
    Balinski and Laraki's tie-break, taking the median scores out again and again, here
    a share of the voters at a time. The totals are then the order of the candidates,
    the first 0 and each next one lower by the gap of its place, so that Highest elects
    the candidate ahead with its gap as the margin; the candidates not remaining get -C.
    A voter marks the ballot once, among all candidates, so the remaining ones of an
    elimination keep their scores; only their order is among them.

    With trim=t, from 0 up to 50 (not included), the mean is a score ballot's trimmed
    mean (_trimmed): t percent of the voters taken off each end, by the score they give
    the candidate. trim=0 is the mean itself, by Ballot.tally; towards 50 it nears the
    median score, and more and more candidates with the same median would tie exactly:
    TRIM_TIE_BREAK of the total is the mean, which decides those ties (majority
    judgment's tie-break is statistic="median"). The totals stay those of the mean, -1 to
    0, and continuous in the shares, so Top, Lead and Eliminate(how="mean") take them.

    With side="low" the trim takes the voters off the lower end only, t from 0 up to 100:
    the mean score of the 100 - t percent of a candidate's voters who give it the most.
    The lowest scores of a candidate are where burying voters put theirs, so up to t
    percent of them change nothing.

    With statistic="median", quantile=q orders the candidates by the grade at the
    quantile q of their voters instead of the median, 0.5 (judgment.py): the smallest
    score that at least q of them give at most, with the same tie-break around it.

    statistic="graduated" is the graduated majority judgment (judgment.py): the highest
    median score is ahead as with "median", and a tie of medians goes by the score plus
    half of (the share of the voters above it - the share below) / the share at it. The
    totals are an order with its gaps as well."""

    ballot: Ballot
    statistic: Literal["mean", "median", "graduated"] = field(default="mean", kw_only=True)
    trim: float = field(default=0, kw_only=True)
    side: Literal["both", "low"] = field(default="both", kw_only=True)
    quantile: float = field(default=0.5, kw_only=True)

    def __post_init__(self):
        _expect(self, self.ballot, Ballot, "a Ballot")
        if not isinstance(self.statistic, str) or self.statistic not in STATISTICS:
            raise ValueError(f'Tally statistic must be "mean", "median" or "graduated", got {self.statistic!r}')
        if not isinstance(self.side, str) or self.side not in SIDES:
            raise ValueError(f'Tally side must be "both" or "low", got {self.side!r}')
        trim = self.trim
        if self.side == "low":
            if isinstance(trim, bool) or not isinstance(trim, int | float) or not 0 <= trim < 100:
                raise ValueError(f'Tally trim with side="low" must be a number from 0 up to 100 (not included), '
                                 f"got {trim!r}")
        elif isinstance(trim, bool) or not isinstance(trim, int | float) or not 0 <= trim < 50:
            raise ValueError(f"Tally trim must be a number from 0 up to 50 (not included), got {trim!r}; "
                             f'50, the median, is statistic="median"')
        if trim and self.statistic != "mean":
            raise ValueError(f'Tally trims only the mean, not statistic="{self.statistic}"')
        q = self.quantile
        if isinstance(q, bool) or not isinstance(q, int | float) or not 0 < q < 1:
            raise ValueError(f"Tally quantile must be a number between 0 and 1, got {q!r}")
        if q != 0.5 and self.statistic != "median":
            raise ValueError('Tally takes a quantile only with statistic="median", whose quantile 0.5 is the median')
        if self.graded:
            _ = self.ballot.needs_graded  # a ballot without scores, or with two scales, fails here

    @property
    def graded(self) -> bool:
        """Whether the totals read the shares of every score (Ballot.grades), not the mean."""
        return self.statistic != "mean" or self.trim != 0

    @property
    def needs(self) -> frozenset[Share]:
        return self.ballot.needs_graded if self.graded else self.ballot.needs

    @property
    def needs_remaining(self) -> frozenset[Share]:
        return self.ballot.needs_graded if self.graded else self.ballot.needs_remaining

    def evaluate(self, voters: Voters, alive: np.ndarray | None = None) -> np.ndarray:
        """CandidateTotals (..., C) among the candidates marked in alive (..., C), all for None."""
        if self.statistic == "median":
            return majority_totals(self.ballot.grades(voters), alive, self.quantile)
        if self.statistic == "graduated":
            return graduated_totals(self.ballot.grades(voters), alive)
        if self.trim:
            return _trimmed(self.ballot.grades(voters), self.trim, alive, low=self.side == "low")
        return self.ballot.tally(voters, alive)

    def __repr__(self):
        statistic = f', statistic="{self.statistic}"' if self.statistic != "mean" else ""
        trim = f", trim={self.trim!r}" if self.trim else ""
        side = f', side="{self.side}"' if self.side != "both" else ""
        quantile = f", quantile={self.quantile!r}" if self.quantile != 0.5 else ""
        return f"Tally({self.ballot!r}{statistic}{trim}{side}{quantile})"


@dataclass(frozen=True)
class Weakest(CandidateTotals):
    """The weakest diff of a candidate, min_{e != c} s[c, e]: its narrowest win, or,
    if it loses somewhere, minus its worst defeat."""

    diffs: PairDiffs

    def __post_init__(self):
        _expect(self, self.diffs, PairDiffs, "PairDiffs")

    @property
    def needs(self) -> frozenset[Share]:
        return self.diffs.needs

    def evaluate(self, voters: Voters) -> np.ndarray:
        return _off_diagonal(self.diffs.evaluate(voters), np.inf).min(axis=-1)

    def __repr__(self):
        return f"Weakest({self.diffs!r})"

# ---------------------------------------------------------------- Measure


class Measure(Block):
    """A number from 0 to 1 at every point, continuous in the shares. Against a
    threshold it is a Condition (Threshold): measure > t is true where it is above t,
    measure < t where it is below."""

    kind = "a Measure"
    needs: frozenset[Share]

    def evaluate(self, voters: Voters) -> np.ndarray:
        """The measure (...)."""
        raise NotImplementedError

    def __gt__(self, threshold):
        return Threshold(self, threshold, above=True)

    def __lt__(self, threshold):
        return Threshold(self, threshold, above=False)


@dataclass(frozen=True)
class _Normalised(Measure):
    """A measure of the totals of a Tally of the mean, normalised by its ballot to 0 to
    1 (Ballot.bounds): a share of the voters for Plurality, the Borda count over C - 1,
    the mean part of the top score for a score ballot. So a threshold means the same for
    any ballot and number of candidates; a trimmed mean is a mean. The totals of a
    median are only an order."""

    totals: Tally

    def __post_init__(self):
        _expect(self, self.totals, Tally, "a Tally (its totals are normalised by its ballot)")
        if self.totals.statistic != "mean":
            raise ValueError(f"{type(self).__name__} normalises the totals of a mean, and those of a median are "
                             f"only an order: {self.totals!r}")

    @property
    def needs(self) -> frozenset[Share]:
        return self.totals.needs

    def _range(self, totals: np.ndarray) -> tuple[float, float]:
        """(lowest total, highest minus lowest) of the ballot among the candidates of totals."""
        low, high = self.totals.ballot.bounds(totals.shape[-1])
        return low, high - low

    def __repr__(self):
        return f"{type(self).__name__}({self.totals!r})"


@dataclass(frozen=True, repr=False)  # the fields and repr of _Normalised, with this name
class Top(_Normalised):
    """The highest total, normalised (_Normalised): Top(Tally(Plurality())) > 0.5 is a
    majority of the first choices,

        Conditional(Top(Tally(Plurality())) > 0.55, fptp, two_round)

    FPTP where someone has 55 % of them, else the two-round system."""

    def evaluate(self, voters: Voters) -> np.ndarray:
        totals = self.totals.evaluate(voters)
        low, span = self._range(totals)
        return (totals.max(axis=-1) - low) / span


@dataclass(frozen=True, repr=False)
class Lead(_Normalised):
    """The lead of the highest total over the second, normalised (_Normalised):
    Lead(Tally(BordaCount())) > 0.02 is a Borda winner 2 % of the C - 1 points ahead.
    The lead is taken before normalising, so it stays between candidates nearly all
    voters give the top score (Score.tally)."""

    def evaluate(self, voters: Voters) -> np.ndarray:
        totals = self.totals.evaluate(voters)
        return _top_two(totals)[1] / self._range(totals)[1]

@dataclass(frozen=True)
class Dominance(Measure):
    """How decisively some candidate beats every other one: the largest, over the
    candidates, of their weakest diff, max_c min_{e != c} s[c, e], and 0 where no one beats
    everyone. On Margins it is the Condorcet winner's narrowest head-to-head margin as a
    share of the voters, 0.1 for 55 % against 45 %:

        Conditional(Dominance(Margins(Pairwise())) > 0.1, condorcet, irv)

    elects the Condorcet winner only where it wins every duel by more than that, and IRV
    elsewhere. Burying voters move a duel by at most the share of them who do, so a
    Condorcet winner that far ahead is still one when they have voted; a narrow one is where
    burial pays, and there the method does not ask the duels. The diffs are antisymmetric
    and at most 1, so the measure is from 0 to 1 and continuous in the shares."""

    diffs: PairDiffs

    def __post_init__(self):
        _expect(self, self.diffs, PairDiffs, "PairDiffs")

    @property
    def needs(self) -> frozenset[Share]:
        return self.diffs.needs

    def evaluate(self, voters: Voters) -> np.ndarray:
        weakest = _off_diagonal(self.diffs.evaluate(voters), np.inf).min(axis=-1)
        return np.clip(weakest.max(axis=-1), 0.0, 1.0)

    def __repr__(self):
        return f"Dominance({self.diffs!r})"

# ---------------------------------------------------------------- Winner


class Winner(Block):
    """Chooses candidates at every point, from the shares in `needs`; a voting method
    chooses one, its winner.

    select() gives the chosen candidates as a mask and the margin. `seats` is how many
    candidates the block chooses at most: 1 for a method, n for Highest(totals, n=n),
    None where that differs from point to point (a Union). No one is chosen in a
    Condorcet cycle, or in a duel that ties (a draw). evaluate() is the method's winner and
    margin, only for one seat. A block defines one of the two; the other follows."""

    kind = "a Winner"
    needs: frozenset[Share]
    seats = 1

    def select(self, voters: Voters) -> Result:
        """(chosen (..., C) bool, margin (...))."""
        winner, margin = self.evaluate(voters)
        return winner[..., None] == np.arange(voters.n_candidates), margin

    def evaluate(self, voters: Voters) -> Result:
        """(winner, margin), both of voters.shape: the chosen candidate, voting.CYCLE
        where no one is chosen."""
        self._one_seat()
        chosen, margin = self.select(voters)
        return np.where(chosen.any(axis=-1), chosen.argmax(axis=-1), CYCLE), margin

    def _one_seat(self):
        """ValueError unless the block chooses one candidate, a winner."""
        if self.seats != 1:
            seats = "a number of candidates" if self.seats is None else f"{self.seats} candidates"
            raise ValueError(f"{self!r} chooses {seats}, not a winner: let a method choose among them, "
                             f"Unbeaten(diffs, among=...)")

    def __or__(self, other):
        return Union(self, other)

    def __eq__(self, other):
        if isinstance(other, Winner):
            return WinnerComparison(self, other, equal=True)
        return NotImplemented

    def __ne__(self, other):
        if isinstance(other, Winner):
            return WinnerComparison(self, other, equal=False)
        return NotImplemented

    def __hash__(self):
        return hash((type(self), *(getattr(self, item.name) for item in fields(self))))

    def same_as(self, other: object) -> bool:
        """Whether `other` is the same method definition (not a voting condition)."""
        return _same_value(self, other)


def _same_value(first, second) -> bool:
    """Structural equality that does not turn Winner comparisons into conditions."""
    if first is second:
        return True
    if type(first) is not type(second):
        return False
    if is_dataclass(first) and not isinstance(first, type):
        return all(_same_value(getattr(first, item.name), getattr(second, item.name)) for item in fields(first))
    if isinstance(first, tuple):
        return len(first) == len(second) and all(_same_value(a, b) for a, b in zip(first, second))
    if isinstance(first, (set, frozenset)):
        return first == second
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_same_value(first[key], second[key]) for key in first)
    return first == second


@dataclass(frozen=True, eq=False)
class Undecided(Winner):
    """A method that elects no candidate, with no additional margin constraint."""

    needs = frozenset()

    def select(self, voters: Voters) -> Result:
        chosen = np.zeros((*voters.shape, voters.n_candidates), dtype=bool)
        return chosen, np.full(voters.shape, np.inf)

    def __repr__(self):
        return "Undecided()"


class Condition(Block):
    """A deferred boolean expression for Conditional: voting-method results compared
    (winner == winner, winner != winner), a Measure against a threshold (measure > t,
    measure < t), and those combined with & and |. evaluate() gives it at every point
    with its margin, 0 where it flips."""

    kind = "a Condition"

    def evaluate(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @property
    def needs(self) -> frozenset[Share]:
        raise NotImplementedError

    def __and__(self, other):
        if not isinstance(other, Condition):
            return NotImplemented
        return CombinedCondition(self, other, "and")

    def __or__(self, other):
        if not isinstance(other, Condition):
            return NotImplemented
        return CombinedCondition(self, other, "or")


@njit(cache=True, nogil=True, error_model="numpy")
def _line(at_most: np.ndarray, state: np.ndarray, d: int, tie_break: float) -> tuple[float, float]:
    """(A, B) of candidate d's trimmed mean (A s + B) / (levels - 1), s = 1 / (1 - 2a), on
    trims a where its thresholds F(k) (at_most[d]) stay where `state` puts them: 0 inside
    the trim, 1 below a, 2 above 1 - a (_trimmed_sweep)."""
    intercept = slope = 0.0
    for k in range(at_most.shape[1]):
        f = at_most[d, k]
        intercept -= tie_break * f
        slope += 2.0 * tie_break * f
        if state[d, k] == 0:
            intercept -= (1.0 - tie_break) * f
            slope += 1.0 - tie_break
        elif state[d, k] == 2:
            intercept -= 1.0 - tie_break
            slope += 2.0 * (1.0 - tie_break)
    return intercept + slope / 2.0, -slope / 2.0


@njit(cache=True, nogil=True, error_model="numpy")
def _trimmed_sweep(grades: np.ndarray, targets: np.ndarray, tie_break: float) -> tuple[np.ndarray, np.ndarray]:
    """For every point p of grades (P, C, levels): whether some trim a from 0 up to 1/2
    (not included) elects targets[p] by the trimmed mean (_trimmed, a tie to the lowest
    index), and the margin: |the most targets[p] leads the best other trimmed mean by at
    any trim|, 0 where that lead crosses 0. Where targets[p] is no candidate (CYCLE, a
    draw), or a candidate has no voters, it is not found and the margin inf.

    Times (1 - 2a) (levels - 1), a trimmed mean is linear in a wherever no threshold F(k)
    of any candidate crosses a or 1 - a (_trimmed), so the trimmed mean itself is linear
    in s = 1 / (1 - 2a): A s + B. On a stretch between two crossings, the candidate wins
    where its line is above every other, an intersection of half-lines (O(C)); its
    largest lead is the maximum of the least of C - 1 lines, which is the least over the
    pairs of lines of the maximum of the two (a linear program in two variables, O(C^2)),
    and only computed where it can exceed the lead found so far. On the last stretch, up
    to a = 1/2, every A is 0: each trimmed mean is its median score, and the tie-break."""
    points, candidates, levels = grades.shape
    steps = levels - 1
    found = np.zeros(points, dtype=np.bool_)
    margins = np.full(points, np.inf)
    at_most = np.empty((candidates, steps))
    state = np.zeros((candidates, steps), dtype=np.int8)
    times = np.empty(candidates * steps)
    which = np.empty(candidates * steps, dtype=np.int64)  # d * steps + k of each crossing
    lines_a = np.empty(candidates)
    lines_b = np.empty(candidates)
    diff_a = np.empty(candidates)
    diff_b = np.empty(candidates)
    at_low = np.empty(candidates)
    at_high = np.empty(candidates)
    for p in range(points):
        c = targets[p]
        if c < 0 or c >= candidates:
            continue
        if candidates == 1:
            found[p] = True
            continue
        n = 0
        valid = True
        for d in range(candidates):
            whole = 0.0
            for k in range(levels):
                whole += grades[p, d, k]
            if not whole > 0:  # no voters, or not a number
                valid = False
            total = 0.0
            for k in range(steps):
                total += grades[p, d, k]
                f = total / whole
                at_most[d, k] = f
                state[d, k] = 0
                if f != 0.5:  # F(k) leaves the trim at a = F(k) below 1/2, at 1 - F(k) above
                    time = f if f < 0.5 else 1.0 - f
                    j = n
                    while j > 0 and times[j - 1] > time:  # insertion: a few dozen at most
                        times[j] = times[j - 1]
                        which[j] = which[j - 1]
                        j -= 1
                    times[j] = time
                    which[j] = d * steps + k
                    n += 1
        if not valid:
            continue
        for d in range(candidates):
            lines_a[d], lines_b[d] = _line(at_most, state, d, tie_break)
        hit = False
        best = -np.inf
        lower = 0.0
        s_low = 1.0
        i = 0
        while True:
            while i < n and times[i] <= lower:  # the crossings at the start of the stretch
                d, k = which[i] // steps, which[i] % steps
                state[d, k] = 1 if at_most[d, k] < 0.5 else 2
                lines_a[d], lines_b[d] = _line(at_most, state, d, tie_break)
                i += 1
            last = i == n
            upper = 0.5 if last else times[i]
            if upper > lower:
                s_high = np.inf if last else 1.0 / (1.0 - 2.0 * upper)
                # c wins on [low, high] of s, where its line is above every other
                low, high, possible = s_low, s_high, not hit
                end_low = end_high = bound = np.inf
                for d in range(candidates):
                    if d == c:
                        continue
                    da = 0.0 if last else lines_a[c] - lines_a[d]
                    db = lines_b[c] - lines_b[d]
                    diff_a[d], diff_b[d] = da, db
                    if possible:
                        if da > 0:
                            low = max(low, -db / da)
                        elif da < 0:
                            high = min(high, -db / da)
                        elif db < 0 or (db == 0 and d < c):
                            possible = False
                    at_low[d] = da * s_low + db
                    at_high[d] = db if last else da * s_high + db
                    end_low = min(end_low, at_low[d])
                    end_high = min(end_high, at_high[d])
                    bound = min(bound, max(at_low[d], at_high[d]))
                if possible and low == high:  # one trim: a lower index ahead of c wins the tie
                    for d in range(c):
                        if diff_a[d] * low + diff_b[d] <= 0:
                            possible = False
                hit = hit or (possible and low <= high)
                # the largest lead of c on the stretch: at an end, or where two lines cross
                stretch = max(end_low, end_high)
                if bound > stretch and bound > best * steps:  # else no crossing inside leads more
                    stretch = bound
                    for d in range(candidates):
                        if d == c:
                            continue
                        for e in range(d + 1, candidates):
                            if e == c:
                                continue
                            pair = max(min(at_low[d], at_low[e]), min(at_high[d], at_high[e]))
                            if diff_a[d] != diff_a[e]:
                                s = (diff_b[e] - diff_b[d]) / (diff_a[d] - diff_a[e])
                                if s_low < s < s_high:
                                    pair = max(pair, diff_a[d] * s + diff_b[d])
                            stretch = min(stretch, pair)
                best = max(best, stretch / steps)
                s_low = s_high
            if last:
                break
            lower = upper
        found[p] = hit
        margins[p] = abs(best)
    return found, margins


@dataclass(frozen=True)
class CoarseTrim:
    """The family of trimmed-mean methods for one coarse score ballot."""

    ballot: Coarse

    def __post_init__(self):
        _expect(self, self.ballot, Coarse, "a Coarse ballot")

    def has_winner(self, method: Winner) -> Condition:
        """A condition true where some trim elects the winner of `method`."""
        _expect(self, method, Winner, "a Winner")
        method._one_seat()
        return TrimmedWinnerCondition(self.ballot, method)

    def __repr__(self):
        return f"CoarseTrim({self.ballot!r})"


@dataclass(frozen=True)
class TrimmedWinnerCondition(Condition):
    ballot: Coarse
    method: Winner

    def __post_init__(self):
        _expect(self, self.ballot, Coarse, "a Coarse ballot")
        _expect(self, self.method, Winner, "a Winner")
        self.method._one_seat()

    @property
    def needs(self) -> frozenset[Share]:
        return self.ballot.needs_graded | self.method.needs

    def evaluate(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        target, method_margin = self.method.evaluate(voters)
        grades = self.ballot.grades(voters)
        flat = np.ascontiguousarray(grades.reshape((-1, *grades.shape[-2:])), dtype=np.float64)
        exists, margins = _trimmed_sweep(flat, np.asarray(target, dtype=np.int64).reshape(-1), TRIM_TIE_BREAK)
        return exists.reshape(voters.shape), np.minimum(margins.reshape(voters.shape), method_margin)

    def __bool__(self):
        raise TypeError("A trimmed-winner condition must be evaluated by Conditional")

    def __repr__(self):
        return f"{CoarseTrim(self.ballot)!r}.has_winner({self.method!r})"


@dataclass(frozen=True)
class WinnerComparison(Condition):
    first: Winner
    second: Winner
    equal: bool

    @property
    def needs(self) -> frozenset[Share]:
        return self.first.needs | self.second.needs

    def evaluate(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        first, first_margin = self.first.select(voters)
        second, second_margin = self.second.select(voters)
        condition = (first == second).all(axis=-1)
        if not self.equal:
            condition = ~condition
        return condition, np.minimum(first_margin, second_margin)

    def __bool__(self):
        # Keep ordinary structural equality checks useful; use the expression only as
        # Conditional's argument to evaluate it against voters.
        same = self.first.same_as(self.second)
        return same if self.equal else not same

    def __repr__(self):
        operator = "==" if self.equal else "!="
        return f"({self.first!r} {operator} {self.second!r})"


@dataclass(frozen=True)
class CombinedCondition(Condition):
    first: Condition
    second: Condition
    operator: Literal["and", "or"]

    @property
    def needs(self) -> frozenset[Share]:
        return self.first.needs | self.second.needs

    def evaluate(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        first, first_margin = self.first.evaluate(voters)
        second, second_margin = self.second.evaluate(voters)
        if self.operator == "and":
            condition = first & second
        else:
            condition = first | second
        return condition, np.minimum(first_margin, second_margin)

    def __bool__(self):
        raise TypeError("A combined voting condition must be evaluated by Conditional")

    def __repr__(self):
        operator = "&" if self.operator == "and" else "|"
        return f"({self.first!r} {operator} {self.second!r})"


@dataclass(frozen=True)
class Threshold(Condition):
    """measure > threshold (above) or measure < threshold: true where the measure is
    above, or below, the threshold, a number from 0 to 1. The measure is continuous in
    the shares, so the condition flips only where it crosses the threshold, and its
    margin is |measure - threshold|. Build it with > or <: Top(totals) > 0.55."""

    measure: Measure
    threshold: float
    above: bool = True

    def __post_init__(self):
        _expect(self, self.measure, Measure, "a Measure")
        t = self.threshold
        if isinstance(t, bool) or not isinstance(t, int | float) or not 0 <= t <= 1:
            raise ValueError(f"the threshold of {self.measure!r} must be a number from 0 to 1, got {t!r}")
        if not isinstance(self.above, bool):
            raise TypeError(f"Threshold above must be a bool, got {self.above!r}")

    @property
    def needs(self) -> frozenset[Share]:
        return self.measure.needs

    def evaluate(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        value = self.measure.evaluate(voters)
        condition = value > self.threshold if self.above else value < self.threshold
        return condition, np.abs(value - self.threshold)

    def __bool__(self):
        raise TypeError("A threshold condition must be evaluated by Conditional")

    def __repr__(self):
        return f"({self.measure!r} {'>' if self.above else '<'} {self.threshold!r})"


def _highest(totals: np.ndarray, n: int) -> Result:
    """(chosen (..., C), margin) of the n highest totals (ties: the lowest index): the
    n-th highest total minus the next, inf with no more than n candidates."""
    if totals.shape[-1] <= n:
        return np.ones(totals.shape, dtype=bool), np.full(totals.shape[:-1], np.inf)
    chosen = np.zeros(totals.shape, dtype=bool)
    rest = np.array(totals)
    for _ in range(n):  # n argmax are faster than sorting a handful of candidates
        top = rest.argmax(axis=-1)[..., None]
        last = np.take_along_axis(rest, top, axis=-1)[..., 0]
        np.put_along_axis(chosen, top, True, axis=-1)
        np.put_along_axis(rest, top, -np.inf, axis=-1)
    return chosen, last - rest.max(axis=-1)


@dataclass(frozen=True, eq=False)
class Eliminate(Winner):
    """Drops candidates round by round until `until` are left, by default one, the winner:

        how="min"   the lowest total goes (ties: the lowest index); the round's gap is
                    the second lowest total minus the lowest
        how="mean"  every total at most the mean of the remaining ones goes; if that is
                    all of them, all totals are equal and the lowest index stays. The
                    round's gap is the smallest distance of a total from the mean. A
                    round that would leave fewer than `until` keeps the `until` highest
                    instead, and the until-th highest minus the next is a gap too. Not
                    of a median (Tally(..., statistic="median")): its totals are only
                    an order
        how="all"   all but the `until` highest go in one round (ties: the lowest index
                    stays); the gap is the until-th highest total minus the next, inf
                    if no more are left

    "min" and "mean" tally the remaining candidates again each round, so their totals are
    a Tally; "all" reads any totals once. The margin is the smallest gap of all rounds,
    like voting.irv_rounds: the candidates left change only where some round's
    elimination flips, and there the gap is 0. Highest(totals, n) is Eliminate(totals,
    how="all", until=n).

    With `among`, only the candidates `among` chooses run. For how="all", the `until`
    highest totals among them stay in one round, a Tally counted among them as in a round.
    For how="min", those candidates are the initial set for the elimination rounds. Where
    `among` chooses fewer than `until`, they all stay; where no one, no one does. The
    margin includes among's and the elimination gaps.
    """

    totals: CandidateTotals
    how: Literal["min", "mean", "all"]
    until: int = 1
    among: Winner | None = None
    _until = "until"  # the name of `until` in error messages; not a field

    def __post_init__(self):
        name = type(self).__name__
        if self.how not in HOW:
            raise ValueError(f'{name} how must be "min", "mean" or "all", got {self.how!r}')
        if self.how == "all":
            _expect(self, self.totals, CandidateTotals, "CandidateTotals")
        else:
            _expect(self, self.totals, Tally, "a Tally (it tallies the remaining candidates again)")
            if self.how == "mean" and self.totals.statistic != "mean":
                raise ValueError(f'{name} how="mean" takes the mean of the totals, and those of a median are '
                                 f'only an order: {self.totals!r}')
        until = self.until
        if isinstance(until, bool) or not isinstance(until, int) or until < 1:
            raise ValueError(f"{name} {self._until} must be a whole number of at least 1, got {until!r}")
        if self.among is not None:
            if self.how == "mean":
                raise ValueError(f'{name} takes among only with how="min" or "all"')
            _expect(self, self.among, Winner, "a Winner as among")

    @property
    def seats(self) -> int:
        return self.until

    @property
    def needs(self) -> frozenset[Share]:
        if self.among is not None:  # a Tally counts again among the finalists
            counted = self.totals.needs_remaining if isinstance(self.totals, Tally) else self.totals.needs
            return counted | self.among.needs
        return self.totals.needs if self.how == "all" else self.totals.needs_remaining

    def evaluate(self, voters: Voters) -> Result:
        self._one_seat()
        if self.among is not None:
            if self.how == "all":
                return self._among(voters)
            running, margin = self.among.select(voters)
            alive, margin = self.remaining(voters, running, margin)
            return np.where(alive.any(axis=-1), alive.argmax(axis=-1), CYCLE), margin
        if self.how == "all":
            return _top_two(self.totals.evaluate(voters))
        # the ballot's own formula is of its mean
        result = None if self.totals.graded else self.totals.ballot.eliminate(voters, self.how)
        return self.rounds(voters) if result is None else result

    def select(self, voters: Voters) -> Result:
        if self.until == 1:
            return super().select(voters)  # from evaluate, which may be the ballot's own formula
        if self.how == "all":
            if self.among is None:
                return _highest(self.totals.evaluate(voters), self.until)
            running, margin = self.among.select(voters)
            totals = self.totals.evaluate(voters, running) if isinstance(self.totals, Tally) \
                else self.totals.evaluate(voters)
            chosen, lead = _highest(np.where(running, totals, -np.inf), self.until)
            chosen &= running
            too_few = running.sum(axis=-1) <= self.until
            lead = np.where(too_few, np.inf, lead)
            none = ~running.any(axis=-1)
            return chosen, np.where(none, margin, np.minimum(margin, lead))
        if self.among is not None:
            running, margin = self.among.select(voters)
            return self.remaining(voters, running, margin)
        return self.remaining(voters)

    def _among(self, voters: Voters) -> Result:
        """evaluate() with `among`: the highest total among the candidates it chooses."""
        running, margin = self.among.select(voters)
        if isinstance(self.totals, Tally):
            totals = self.totals.evaluate(voters, running)
        else:
            totals = self.totals.evaluate(voters)
        none = ~running.any(axis=-1)  # all compare there (no -inf - -inf), but no one wins
        winner, lead = _top_two(np.where(running | none[..., None], totals, -np.inf))
        return np.where(none, CYCLE, winner), np.where(none, margin, np.minimum(margin, lead))

    def rounds(self, voters: Voters) -> Result:
        """evaluate() with one tally per round, whatever formula the ballot has of its
        own (Ballot.eliminate)."""
        if self.among is None:
            alive, margin = self.remaining(voters)
        else:
            running, margin = self.among.select(voters)
            alive, margin = self.remaining(voters, running, margin)
        return np.where(alive.any(axis=-1), alive.argmax(axis=-1), CYCLE), margin

    def remaining(self, voters: Voters, alive: np.ndarray | None = None,
                  margin: np.ndarray | None = None) -> Result:
        """select() of "min" and "mean", with one tally per round, optionally starting
        from a set of finalists and its margin."""
        n = voters.n_candidates
        alive = np.ones((*voters.shape, n), dtype=bool) if alive is None else np.ascontiguousarray(alive).copy()
        margin = np.full(voters.shape, np.inf) if margin is None else np.array(margin, copy=True)
        drop = drop_lowest if self.how == "min" else drop_below_mean
        for _ in range(n - self.until):  # every round drops at least one candidate
            totals = self.totals.evaluate(voters, alive)
            gap = drop(totals, alive) if self.until == 1 else self._round(drop, totals, alive)
            np.minimum(margin, gap, out=margin)
            if self.how == "mean" and alive.sum(axis=-1).max() <= self.until:  # often done early
                break
        return alive, margin

    def _round(self, drop, totals: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """drop() on alive (..., C) in place where more than `until` are left; where it
        leaves fewer, the `until` highest totals stay instead. Returns the gap."""
        before = alive.copy()
        done = before.sum(axis=-1) <= self.until
        gap = drop(totals, alive)
        alive[done], gap[done] = before[done], np.inf
        short = alive.sum(axis=-1) < self.until
        if short.any():
            kept, lead = _highest(np.where(before, totals, -np.inf)[short], self.until)
            alive[short], gap[short] = kept, np.minimum(gap[short], lead)
        return gap

    def __repr__(self):
        until = f", until={self.until!r}" if self.until != 1 else ""
        among = f", among={self.among!r}" if self.among is not None else ""
        return f'Eliminate({self.totals!r}, how="{self.how}"{until}{among})'


class Highest(Eliminate):
    """The n highest totals, by default one, the winner (ties: the lowest index). The
    margin is the n-th highest total minus the next: for one, the winner's lead over the
    second. Eliminate(totals, how="all", until=n) by its own name."""

    _until = "n"

    def __init__(self, totals: CandidateTotals, n: int = 1, among: Winner | None = None):
        super().__init__(totals, "all", n, among)

    @property
    def n(self) -> int:
        return self.until

    def __repr__(self):
        n = f", n={self.n!r}" if self.n != 1 else ""
        among = f", among={self.among!r}" if self.among is not None else ""
        return f"Highest({self.totals!r}{n}{among})"


@dataclass(frozen=True)
class Drawn(Winner):
    """The highest trimmed mean of a score ballot, Highest(totals) for a Tally with a
    trim, but with its exact ties a draw (voting.draw) instead of going by the mean
    (TRIM_TIE_BREAK): where every threshold of two candidates is outside the trim, both
    are their median score, so the draws are whole areas of the diagram. select()
    chooses every candidate of a draw.

    The margin of a winner is its lead over the second trimmed mean. That of a draw is
    the smaller of its lead over the highest trimmed mean outside it and how far the
    thresholds of its candidates are from entering the trim, min over them of
    max(a - F(k), F(k) - (1 - a)) / ((1 - 2a) (levels - 1)): by as much the trimmed
    mean of the candidate changes once one does (_trimmed). Both are 0 where the draw
    ends, and the lead of the winner there too."""

    totals: Tally

    def __post_init__(self):
        _expect(self, self.totals, Tally, "a Tally with a trim")
        if self.totals.statistic != "mean":
            raise ValueError(f"Drawn takes a trimmed mean, not the median: {self.totals!r}")
        if self.totals.side != "both":
            raise ValueError(f"Drawn takes a mean trimmed at both ends: {self.totals!r}")
        _ = self.totals.ballot.needs_graded  # a ballot without scores fails here

    @property
    def needs(self) -> frozenset[Share]:
        return self.totals.ballot.needs_graded

    def _draws(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        """(the candidates of the highest trimmed mean (..., C), the margin (...))."""
        grades = self.totals.ballot.grades(voters)
        a, steps = self.totals.trim / 100, grades.shape[-1] - 1
        totals = _trimmed(grades, self.totals.trim, None, tie_break=0)
        top = totals.max(axis=-1, keepdims=True)
        chosen = totals == top
        lead = (top[..., 0] - np.where(chosen, -np.inf, totals).max(axis=-1))  # inf if all tie
        at_most = _at_most(grades)
        outside = np.maximum(a - at_most, at_most - (1 - a)).min(axis=-1) / ((1 - 2 * a) * steps)
        slack = np.maximum(np.where(chosen, outside, np.inf).min(axis=-1), 0.0)
        several = chosen.sum(axis=-1) > 1
        return chosen, np.where(several, np.minimum(lead, slack), lead)

    def select(self, voters: Voters) -> Result:
        return self._draws(voters)

    def evaluate(self, voters: Voters) -> Result:
        chosen, margin = self._draws(voters)
        one = chosen.sum(axis=-1) == 1
        return np.where(one, chosen.argmax(axis=-1), draw(chosen)), margin

    def __repr__(self):
        return f"Drawn({self.totals!r})"


@dataclass(frozen=True, eq=False)
class DescendingCoalitions(Winner):
    """Descending acquiescing coalitions (DAC, Woodall). A voter acquiesces to a set of
    candidates if they rank no candidate outside it above one in it, and every set scores
    the share of the voters who acquiesce to it. From the highest score down, each set
    makes the candidates outside it ineligible, unless that would leave no one eligible;
    when one is left, it wins. On a complete ranking those sets are its first k
    candidates, all of them ranked above all others, so this is also descending solid
    coalitions (DSC).

    A candidate with a majority of the first choices wins, and where a majority ranks a
    set of candidates above all others, one of them wins: two sets with more than half
    of the voters share some, and a voter's sets are nested, so those sets form a chain
    and come first.

    The margin is the smallest gap of any round (voting.descending_coalitions): the
    highest score of a set that would change the eligible candidates minus that of the
    highest one that would leave none of those it keeps. It is 0 only where the winner
    changes.
    """

    needs = frozenset({PROFILE})

    def evaluate(self, voters: Voters) -> Result:
        return descending_coalitions(voters.rankings, voters.probs, voters.bullet)


@dataclass(frozen=True, eq=False)
class Bucklin(Winner):
    """Bucklin voting: the first choices are counted, and if no candidate has more than
    half of the voters, the second choices are added, then the third, until someone has;
    the candidate with the most votes in that round wins. With complete rankings the
    round before the last always has a majority for someone.

    A bullet ballot (Voters.bullet) ranks its first choice first and all others equal
    below it, so it counts for its first choice in every round and for no one else; if
    that leaves no majority in any round, the last round decides.

    The winner changes where another candidate takes the lead of the deciding round, or
    where the round does: where its leader falls to half of the voters, or the leader of
    the round before reaches half. The margin is the smallest of the three gaps."""

    needs = frozenset({PROFILE})

    def evaluate(self, voters: Voters) -> Result:
        rankings, probs = np.asarray(voters.rankings), voters.probs
        n = rankings.shape[1]
        points = probs.reshape(-1, probs.shape[-1])
        counted = np.zeros((len(points), n)) if voters.bullet is None else np.array(voters.bullet).reshape(-1, n)
        places = np.eye(n, dtype=probs.dtype)
        rounds = max(n - 1, 1)
        totals = np.empty((rounds, len(points), n))
        for k in range(rounds):  # the votes of round k + 1: those of the first k + 1 places
            counted = counted + points @ places[rankings[:, k]]
            totals[k] = counted
        top = totals.max(axis=-1)  # (rounds, P)
        decided = top > 0.5
        deciding = np.where(decided.any(axis=0), decided.argmax(axis=0), rounds - 1)
        at = np.arange(len(points))
        winner, lead = _top_two(totals[deciding, at])
        leader = top[deciding, at]
        gap = np.where(decided[deciding, at], leader - 0.5, np.inf)  # an undecided last round stays the last
        before = np.where(deciding > 0, 0.5 - top[np.maximum(deciding - 1, 0), at], np.inf)
        margin = np.minimum(lead, np.minimum(gap, before))
        return winner.reshape(voters.shape), margin.reshape(voters.shape)

    def __repr__(self):
        return "Bucklin()"


@dataclass(frozen=True, eq=False)
class Unbeaten(Winner):
    """The candidate no one beats, or the one beaten the least. beaten[e] = max_{f != e}
    s[f, e] is the strongest diff into e: negative if e beats everyone, positive if
    someone beats e. The winner has the lowest beaten (ties: the lowest index).

    Its margin is the smallest max(beaten[e], 0) over the other candidates e: how far
    the closest of them is from being unbeaten, which is when the winner would change.

    PairDiffs that are not transitive can form a cycle. Then the winner must also beat
    everyone (beaten < 0), or no one wins (voting.CYCLE), and since that flips where the
    winner's beaten crosses 0, |beaten| of the winner is a gap too: the margin is at
    most that. Transitive diffs leave it out: someone is always unbeaten, and on
    strongest paths the winner's beaten is 0 on whole areas, where the widest paths to
    and from another candidate share their weakest diff.

    With `among` only the candidates `among` chooses run, and only against each other
    (the diffs themselves, strongest paths too, are those of all candidates). Two of
    them are a duel: the one who beats the other wins. A tie is a draw, no one, on diffs
    that are not transitive, and the lowest index on transitive ones, as above. Where `among` chooses one, it wins; where no one, no one does. The
    margin is the smaller of among's and the one among them.

    With `against` and `order` (both or neither) only one candidate has to stay unbeaten,
    the king: the winner of `against`. Its challengers are the candidates c who beat it,
    s[c, king] > 0. Without challengers the king wins, otherwise the challenger with the
    highest `order` total does (ties: the lowest index), in one step: no one challenges
    that winner in turn. Where `against` elects no one, the point stays a voting.CYCLE
    with the margin of `against`. Elsewhere the margin is the smallest of three gaps:

        the margin of `against`             the king changes
        min_{c != king} |s[c, king]|        a candidate starts or stops being a challenger
        the best challenger's lead in       another challenger wins; inf with fewer than
        `order` over the second             two challengers
    """

    diffs: PairDiffs
    against: Winner | None = None
    order: CandidateTotals | None = None
    among: Winner | None = None

    def __post_init__(self):
        _expect(self, self.diffs, PairDiffs, "PairDiffs")
        if (self.against is None) != (self.order is None):
            raise ValueError("Unbeaten takes against and order together, or neither")
        if self.against is not None:
            if self.among is not None:
                raise ValueError("Unbeaten takes among or against, not both")
            _expect(self, self.against, Winner, "a Winner as against")
            _expect(self, self.order, CandidateTotals, "CandidateTotals as order")
            if self.against.seats != 1:
                raise ValueError(f"Unbeaten against must choose one candidate, the king, "
                                 f"not {self.against!r}")
        if self.among is not None:
            _expect(self, self.among, Winner, "a Winner as among")

    @property
    def needs(self) -> frozenset[Share]:
        needs = self.diffs.needs
        if self.against is not None:
            needs |= self.against.needs | self.order.needs
        if self.among is not None:
            needs |= self.among.needs
        return needs

    def evaluate(self, voters: Voters) -> Result:
        plain = self.against is None and self.among is None
        result = self.diffs.unbeaten(voters) if plain else None
        return self.decide(voters) if result is None else result

    def decide(self, voters: Voters) -> Result:
        """evaluate() on the diffs as they are, whatever formula they have of their own
        (PairDiffs.unbeaten)."""
        diffs = self.diffs.evaluate(voters)
        if self.against is not None:
            return _challenged(diffs, *self.against.evaluate(voters), self.order.evaluate(voters))
        if self.among is None:
            return _unbeaten(diffs, self.diffs.transitive)
        running, margin = self.among.select(voters)
        winner, gap = _unbeaten(diffs, self.diffs.transitive, running)
        return winner, np.minimum(margin, gap)

    def __repr__(self):
        args = [repr(self.diffs)]
        if self.against is not None:
            args += [f"against={self.against!r}", f"order={self.order!r}"]
        if self.among is not None:
            args.append(f"among={self.among!r}")
        return f"Unbeaten({', '.join(args)})"


def _most(finalists: Winner) -> float:
    """How many candidates a Winner chooses at most, inf where it does not say."""
    if isinstance(finalists, Union):
        return _most(finalists.first) + _most(finalists.second)
    if isinstance(finalists, Conditional):
        return max(_most(finalists.when_true), _most(finalists.when_false))
    return np.inf if finalists.seats is None else finalists.seats


@dataclass(frozen=True, eq=False)
class SecondRound(Winner):
    """A second round of voting between the candidates `among` chooses, two at most, e.g.

        SecondRound(Highest(Tally(Plurality()), n=2))    the two-round system
        SecondRound(koth | irv)                          between the winners of two methods

    Unbeaten(Margins(Pairwise()), among=finalists) counts the same ballots again, so where
    some of the voters vote strategically (strategic.py) it reads the rankings they cast for
    the first round. Here all voters come again and vote sincerely (Voters.before): with two
    candidates a vote for the one they like less can only elect it. With three it could pay
    again, so more finalists are an error. The one more voters rank higher wins, a tie is a
    draw (no one), and a finalist alone wins. The margin is the smaller of the finalists' and
    the duel's. Without strategic voters the two are the same method."""

    among: Winner

    def __post_init__(self):
        _expect(self, self.among, Winner, "a Winner")
        if _most(self.among) > 2:
            raise ValueError(f"SecondRound takes two finalists at most, as voters are sincere only "
                             f"between two: {self.among!r} can choose more")

    @property
    def needs(self) -> frozenset[Share]:
        return frozenset({PAIRWISE}) | self.among.needs

    def evaluate(self, voters: Voters) -> Result:
        running, margin = self.among.select(voters)
        winner, gap = _unbeaten(Margins(Pairwise()).evaluate(voters.before({PAIRWISE})), False, running)
        return winner, np.minimum(margin, gap)

    def __repr__(self):
        return f"SecondRound({self.among!r})"


@dataclass(frozen=True, eq=False)
class Smith(Winner):
    """The Smith set: the smallest set of candidates who each beat every candidate
    outside it, the Condorcet winner alone where there is one. A candidate is in it if
    it reaches every other one along the diffs, each candidate beating or tying the
    next, so a tie between a candidate in it and one outside brings that one in. As
    `among` it makes a method elect from the top cycle, a Condorcet method:

        Highest(Tally(ballot), among=Smith(Margins(Pairwise())))                 Smith//Score
        Eliminate(Tally(Plurality()), how="min", among=Smith(Margins(Pairwise())))  Smith//IRV

    With majority=q a candidate beats another only with q of the voters, from 0.5 (the
    default, a majority) to 1: where the diff is above by = 2 q - 1, the margin of q of the
    voters over the rest on Margins, and the same lead on ScoreComparisons, whose voters
    with equal scores abstain. A pair that neither one wins so counts as a tie, and the
    set grows as q does: Smith(Margins(Pairwise()), majority=0.55) keeps a Condorcet
    winner alone only where it beats everyone with 55% of the voters; elsewhere also the
    candidates it beats with less, and those they do not lose to so, for the method to
    choose from. A method among them is no longer a Condorcet method. Below 0.5 two
    candidates could each beat all others, and there would be no smallest set.

    The set changes only where a candidate outside starts to beat one inside, or where
    the candidates inside stop reaching each other. The margin is the smallest change of
    the diffs, each by at most that much, that changes the set, the smaller of

        min s[c, e] - by over c inside, e outside   the weakest win over a candidate outside
        min p[c, e] over c != e inside              the weakest strongest path inside, of
                                                    strengths p as in StrongestPaths over
                                                    the diffs s + by

    A smaller change keeps all of them positive, and so the set. A larger one can undo
    that win, or let the candidates c does not reach by paths stronger than p[c, e], e
    among them, beat every one it does, so the set shrinks. As a distance the margin is
    continuous, also where a diff inside flips but the set stays, and it is 0 wherever
    the set changes.

    The diffs must be able to form a cycle: the Smith set of transitive ones is only the
    candidates no one beats (Unbeaten), and strongest paths tie on whole areas, where the
    margin would be 0."""

    diffs: PairDiffs
    majority: float = field(default=0.5, kw_only=True)
    seats = None  # the number differs from point to point; not a field

    def __post_init__(self):
        _expect(self, self.diffs, PairDiffs, "PairDiffs")
        if self.diffs.transitive:
            raise ValueError(f"Smith expects PairDiffs that can form a cycle, got transitive ones, of which it is "
                             f"only the candidates no one beats (Unbeaten): {self.diffs!r}")
        q = self.majority
        if isinstance(q, bool) or not isinstance(q, int | float) or not 0.5 <= q <= 1:
            raise ValueError(f"Smith majority must be a number from 0.5 to 1, got {q!r}: below 0.5 two candidates "
                             f"could each beat all others")

    @property
    def by(self) -> float:
        """How much a diff must exceed for a candidate to beat another: 2 majority - 1."""
        return 2 * self.majority - 1

    @property
    def needs(self) -> frozenset[Share]:
        return self.diffs.needs

    def select(self, voters: Voters) -> Result:
        return _smith(self.diffs.evaluate(voters), self.by)

    def __repr__(self):
        majority = f", majority={self.majority!r}" if self.majority != 0.5 else ""
        return f"Smith({self.diffs!r}{majority})"


@dataclass(frozen=True, eq=False)
class Conditional(Winner):
    """Choose `when_true` or `when_false` according to `condition`.

    A Winner used as the condition is true wherever it elects a candidate. A Condition
    compares methods' results, or a Measure with a threshold, and combines those with
    `&` and `|`. The result margin is the smallest of the condition and chosen branch
    gaps.
    """

    condition: Winner | Condition
    when_true: Winner
    when_false: Winner

    def __post_init__(self):
        if not isinstance(self.condition, (Winner, Condition)):
            raise TypeError(f"Conditional expects a Winner or Condition, got "
                            f"{type(self.condition).__name__} {self.condition!r}")
        _expect(self, self.when_true, Winner, "a Winner as when_true")
        _expect(self, self.when_false, Winner, "a Winner as when_false")

    @property
    def seats(self) -> int | None:
        return self.when_true.seats if self.when_true.seats == self.when_false.seats else None

    @property
    def needs(self) -> frozenset[Share]:
        return self.condition.needs | self.when_true.needs | self.when_false.needs

    def _condition(self, voters: Voters) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(self.condition, Winner):
            winner, margin = self.condition.evaluate(voters)
            condition = winner != CYCLE
        else:
            condition, margin = self.condition.evaluate(voters)
        return condition, margin

    def select(self, voters: Voters) -> Result:
        condition, condition_margin = self._condition(voters)
        yes, yes_margin = self.when_true.select(voters)
        no, no_margin = self.when_false.select(voters)
        chosen = np.where(condition[..., None], yes, no)
        margin = np.where(condition, yes_margin, no_margin)
        return chosen, np.minimum(condition_margin, margin)

    def __repr__(self):
        return (f"Conditional({self.condition!r}, when_true={self.when_true!r}, "
                f"when_false={self.when_false!r})")


@dataclass(frozen=True, eq=False)
class Union(Winner):
    """first | second: the candidates either one chooses, e.g. the winners of two methods
    as the finalists of a runoff, Unbeaten(diffs, among=koth | irv). The margin is the
    smaller of the two: the candidates change where either one's do."""

    first: Winner
    second: Winner
    seats = None  # one or two winners; not a field

    def __post_init__(self):
        _expect(self, self.first, Winner, "a Winner")
        _expect(self, self.second, Winner, "a Winner")

    @property
    def needs(self) -> frozenset[Share]:
        return self.first.needs | self.second.needs

    def select(self, voters: Voters) -> Result:
        first, margin = self.first.select(voters)
        second, gap = self.second.select(voters)
        return first | second, np.minimum(margin, gap)

    def __repr__(self):
        second = f"({self.second!r})" if isinstance(self.second, Union) else repr(self.second)
        return f"{self.first!r} | {second}"


@dataclass(frozen=True, eq=False)
class Others(Winner):
    """All candidates but those `but` chooses, for another method to choose among, e.g. the best
    by the median score beside the winner of minimax:

        minimax | Highest(Tally(ballot, statistic="median"), among=Others(minimax))

    Where `but` chooses no one, in a cycle or a draw, that is all candidates. The margin is that
    of `but`: the others change where its candidates do."""

    but: Winner
    seats = None  # the number differs with the candidates; not a field

    def __post_init__(self):
        _expect(self, self.but, Winner, "a Winner")

    @property
    def needs(self) -> frozenset[Share]:
        return self.but.needs

    def select(self, voters: Voters) -> Result:
        chosen, margin = self.but.select(voters)
        return ~chosen, margin

    def __repr__(self):
        return f"Others({self.but!r})"
