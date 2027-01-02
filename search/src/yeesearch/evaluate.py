"""The objective of the search: how far a method's winners are from the nearest candidate,
where some of the voters vote tactically, over a set of configurations; lower is better.

    J = trimmed mean over configurations k of sum over SCENARIOS s of WEIGHTS[s] e_ks(m) + NODE_COST size(m)

No one knows how voters would bury, and a method searched for against one model of burial
may be good against that one only. So a quarter of J is a stress test and the rest a tactic that
pays (scenarios):

    sincere     no one buries: reported, but of no weight in J
    both_first  a stress test: both camps bury at every point, also where that does not
                pay, against the two candidates with the most first choices (Burial's
                default poll, the burial of the web UI as it starts)
    both_score  the same against the two with the highest mean scores (SCORE_POLL)
    answered    the camp of the frontrunner who loses buries the winner, or helps a weak third
                candidate too, a pushover theirs would beat in a runoff, only where that pays
                and the camp of the winner has no answer to it (Burial only_if_pays, answered,
                pushover), against the two with the highest mean scores
    unanswered  the same where the camp of the winner does not answer: reported, but of no
                weight in J

The pushover is the candidate with the highest mean score of those that the camp's own beats
head to head (strategic.pushed): one for a camp and a point, the same for every method. Those who
help it give it the top score and rank it directly below their first choice, and bury the winner.
The camp of the winner answers a burial by burying back, or the pushover as well, and the help by
burying both. With every candidate raised or buried by either camp instead, whichever pays and
whichever answer holds, the answered errors of 19 methods are 0.0003 more or less on average, and
0.0014 at most (2027-01-01, 228 configurations of no set).

Nor does anyone know how many would, and it differs between elections: the share of the
voters who bury is random, of the Beta distribution with the mean and the standard deviation
BURYING, and e_ks the mean over it. The errors grow faster than the share, so elections with
much burial count for more than their number. The mean is that over a few SHARES of the
voters with weights (Gauss-Jacobi quadrature), exact for an error that is a polynomial of
the share of degree 2 len(SHARES) - 1. Elections where hardly anyone buries are in it, so
sincere voters need no weight of their own.

The frontrunners are the same for every method, so that all are scored at the same points
in the same scenario; the mean score names nearly those that the method's own count does.

size(m) the complexity of m (yeesearch.complexity): how long it takes to describe it. A block
costs what is inside it, once a method, and each block written; a part used twice (in a
condition and in a branch) is written once, and one repeated with a change costs only the
change.

e_ks is the error of the method over the error of a random winner, on the focus region of the
Yee diagram of k (around the candidates) and the places of errors beyond it, weighing less the
farther they are from it (yeelab.margin.metrics.extended_agreement, but a point without a
winner counts as won by the farthest candidate), each point of the voter grid
drawn at the geometric median of its voters as the web UI starts (PIXEL_MEDIAN). The web UI shows
its square root; J is the mean of e itself: 40 % there in half of the configurations and 0 in the rest is
twice as bad as 20 % in all. The mean leaves out the TRIM of the configurations the method
does best on and the TRIM it does worst on, so that a few configurations do not decide it. A
method that fails or takes too long scores inf (yeesearch.pool).

What a method elects in the scenarios of one share follows from what it elects where the
voters vote in one of eleven ways (STATES, elected)."""

import math
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import count

import numpy as np
from numba import njit
from scipy.special import roots_jacobi

from yeelab.build import Burial, Highest, Tally, Winner
from yeelab.build.blocks import Block, Condition
from yeelab.build.methods import score_ballot
from yeelab.build.strategic import POLL, burying, pushed
from yeelab.build.voters import FIRST, PAIRWISE, PROFILE, Ballots, Voters
from yeelab.margin import regions, shares
from yeelab.margin.metrics import FOCUS_FADE, FOCUS_ROUND, _area_weights, _scale, extended, fade, focus_distance

from yeesearch.complexity import complexity
from yeesearch.configs import Config
from yeesearch.grammar import needs as grammar_needs

NEEDS = grammar_needs()  # the shares cached for every configuration
# a configuration is read on every score ballot of the grammar in turns: each one's table is
# built once if all of them are kept (yeelab keeps fewer, which built each several times)
shares.keep_ballots(max(shares.BALLOT_TABLES, 2 + sum(isinstance(share, Ballots) for share in NEEDS)))

# the mean and the standard deviation of the share of the voters who bury (2026-12-30; before 0.3 in every election)
BURYING = (0.3, 0.15)


def representative(mean: float, deviation: float, count: int) -> tuple[tuple[float, float], ...]:
    """`count` shares and their weights that stand for the Beta distribution with this mean
    and standard deviation: the weighed mean of a polynomial of degree 2 count - 1 is its mean."""
    total = mean * (1 - mean) / deviation**2 - 1  # of the parameters of the Beta distribution
    at, weights = roots_jacobi(count, (1 - mean) * total - 1, mean * total - 1)
    return tuple(zip(((at + 1) / 2).tolist(), (weights / weights.sum()).tolist()))


# 0.18 and 0.49, weighing 0.62 and 0.38: with three the known methods come in the same order, their J within 0.0002
SHARES = representative(*BURYING, 2)
BURIED = f"bury{BURYING[0]:g}-{BURYING[1]:g}x{len(SHARES)}"  # what results over SHARES are kept by
SCORE_POLL = Highest(Tally(score_ballot), n=2)  # the two with the highest mean scores
PUSHOVER = Tally(score_ballot)  # the count that a camp chooses the third candidate to help by (Burial)
# of each scenario in J (2026-12-31; before 1/4, 1/4 and 1/2); "answered" with pushovers since 2027-01-01
WEIGHTS = {"sincere": 0.0, "both_first": 1 / 8, "both_score": 1 / 8, "answered": 3 / 4, "unanswered": 0.0}
SCENARIOS = tuple(WEIGHTS)
# what a camp does: it buries the other frontrunner, or helps its pushover too, or buries that of the other camp too
BURY, PUSH, BOTH = "bury", "push", "both"
# how the voters vote in each state: sincerely, or against the frontrunners of a poll as the camp of the first one
# and that of the second do, None that it votes sincerely
STATES = ((None, None, None), (POLL, BURY, BURY), (SCORE_POLL, BURY, BURY),
          (SCORE_POLL, BURY, None), (SCORE_POLL, None, BURY), (SCORE_POLL, BURY, BOTH), (SCORE_POLL, BOTH, BURY),
          (SCORE_POLL, PUSH, None), (SCORE_POLL, None, PUSH), (SCORE_POLL, PUSH, BOTH), (SCORE_POLL, BOTH, PUSH))
NODE_COST = 0.00015  # a unit of complexity: 15 of them cost 0.0023, an eighth of a typical J (0.0001 before 2026-12-31)
TRIM = 0.05  # of the configurations left out of J's mean at each end, for each method
PIXEL_MEDIAN = "geometric"  # where a point of the voter grid is drawn: as the web UI starts (Scorer)
# what the errors are of: caches are kept apart by it (before 2026-12-31 0.8 of the focus region, 0.2 of the diagram)
SCORER = f"{PIXEL_MEDIAN}-fade{FOCUS_FADE:g}-{'-'.join(SCENARIOS)}"
MEMO_BYTES = 256 * 2**20  # of the results of subtrees a process remembers (Memo)


def scenarios(method, share: float) -> dict:
    """{name: method as the voters vote} of SCENARIOS, `share` of them voting tactically."""
    return {"sincere": method, "both_first": Burial(method, share),
            "both_score": Burial(method, share, poll=SCORE_POLL),
            "answered": Burial(method, share, poll=SCORE_POLL, only_if_pays=True, answered=True, pushover=PUSHOVER),
            "unanswered": Burial(method, share, poll=SCORE_POLL, only_if_pays=True, pushover=PUSHOVER)}


def elected(states: np.ndarray, frontrunners: np.ndarray) -> np.ndarray:
    """The winners (5, ...) of SCENARIOS from the winners (11, ...) of STATES at the same
    points, whose frontrunners by SCORE_POLL are `frontrunners` (..., 2). The answered
    tactics go as Burial has them: where one frontrunner wins sincerely, the other one wins
    instead if it does with its camp burying or helping a pushover alone, unless the first one
    still wins with its camp answering that."""
    sincere, both_first, both_score = states[:3]
    answered, unanswered = sincere, sincere
    for camp in (0, 1):
        mine, other = frontrunners[..., camp], frontrunners[..., 1 - camp]
        buries, helps = states[3 + camp] == mine, states[7 + camp] == mine
        unanswered = np.where((sincere == other) & (buries | helps), mine, unanswered)
        buries &= (both_score != other) & (states[5 + camp] != other)
        helps &= states[9 + camp] != other
        answered = np.where((sincere == other) & (buries | helps), mine, answered)
    return np.stack([sincere, both_first, both_score, answered, unanswered])


@njit(cache=True, nogil=True, error_model="numpy")
def _sums(winners, lost, chance, core, out):
    """metrics.extended of each of `winners` (N, points), negative for no one, into `out` (N, 2)."""
    mine = np.empty(len(chance))
    for n in range(len(winners)):
        for p in range(len(chance)):
            mine[p] = lost[p, winners[n, p]]
        out[n] = extended(mine, chance, core)


class Scorer:
    """What every winner loses at every point of the grid of one configuration, to score many
    methods' winners fast: `lost` (G, G, C + 1), the last where no one wins, that of the farthest
    candidate; `chance` (G, G) what a random winner does; both times what the point weighs,
    `weight` (G, G); and `core` (G, G), the points of the focus region, which always count (metrics.extended_agreement)."""

    def __init__(self, config: Config, size: int, pixel_median: str = PIXEL_MEDIAN):
        """`pixel_median` "geometric": each point of the voter grid drawn at the geometric
        median of its voters, as the web UI starts (regions.geometric_grid), the points it
        does not keep weighing 0; "marginal": at the median of each coordinate, the
        library's default and the search's before 2026-10-28."""
        candidates = config.array
        coords = regions.grid(size, config.model.pixels)[0]
        keep = np.ones(len(coords), dtype=bool)
        if pixel_median == "geometric":
            keep, points = regions.geometric_grid(config.model, size)
        else:
            points = np.stack(np.meshgrid(coords, coords, indexing="ij"), axis=-1)
        distances = np.linalg.norm(points[..., None, :] - candidates, axis=-1)
        regret = distances - distances.min(axis=-1, keepdims=True)
        every = regret / (regret + _scale(candidates))
        away = focus_distance(points, candidates, config.deviation) - FOCUS_ROUND * config.deviation
        away -= max(away.min(), 0)  # a region too small for the grid: the nearest point
        weight = _area_weights(points) * fade(away, config.deviation)
        kept = np.ix_(keep, keep)
        self.lost = np.zeros((len(coords), len(coords), len(candidates) + 1))
        self.lost[kept] = np.concatenate([every, every.max(axis=-1, keepdims=True)], axis=-1) * weight[..., None]
        self.weight = np.zeros(self.lost.shape[:2])
        self.weight[kept] = weight
        self.chance, self.core = np.zeros(self.lost.shape[:2]), np.zeros(self.lost.shape[:2], dtype=bool)
        self.chance[kept], self.core[kept] = every.mean(axis=-1) * weight, away <= 0

    def sums(self, winners: np.ndarray) -> np.ndarray:
        """(..., 2): what winners (..., G, G) lose where it counts, and what a random winner does there."""
        flat = np.ascontiguousarray(np.maximum(winners, -1).reshape(-1, self.chance.size), dtype=np.int64)
        out = np.empty((len(flat), 2))
        _sums(flat, self.lost.reshape(self.chance.size, -1), self.chance.ravel(), self.core.ravel(), out)
        return out.reshape(*winners.shape[:-2], 2)

    def relative(self, winner: np.ndarray) -> float:
        loss, chance = self.sums(winner)
        return float(loss / chance)


def restricted(voters: Voters, needs: frozenset) -> Voters:
    """The voters with only the shares in `needs`: strategic voters move every share they
    have, so a method is evaluated fastest on the shares it reads."""
    def keep(shares):
        kept = {key: value for key, value in (shares or {}).items() if key in needs}
        return kept or None

    profile = PROFILE in needs
    ballots = keep(voters.ballots)
    return replace(voters, first=voters.first if FIRST in needs else None,
                   pairwise=voters.pairwise if PAIRWISE in needs else None,
                   rankings=voters.rankings if profile else None, probs=voters.probs if profile else None,
                   unscored=keep(voters.unscored), scored_pairwise=keep(voters.scored_pairwise),
                   graded=keep(voters.graded), ballots=ballots, cells=voters.cells if ballots else None)


class MemoGrid:
    """A score ballot on the voter grid (margin.shares.ScoreGrid) that remembers what it
    gives: the score shares that burying voters move depend on the configuration, the
    frontrunners and the points they are frontrunners at, which a poll names alike for
    every method, and not on the method; ScoreGrid computes them again on every call.
    Copies are handed out, since the callers may change them in place."""

    def __init__(self, grid):
        self.grid = grid
        self.memo = {}

    def _remembered(self, name: str, cells: np.ndarray, *args, **options):
        key = (name, args, tuple(sorted(options.items())), cells.shape, cells.tobytes())
        if key not in self.memo:
            self.memo[key] = getattr(self.grid, name)(*args, cells, **options)
        return self.memo[key].copy()

    def taken(self, a, b, cells, mask=None):
        return self._remembered("taken", cells, a, b, mask=mask) if mask is None else self.grid.taken(a, b, cells, mask)

    def added(self, a, b, cells, mask=None):
        return self._remembered("added", cells, a, b, mask=mask) if mask is None else self.grid.added(a, b, cells, mask)

    def moved_grades(self, a, b, cells, mask=None):
        if mask is not None:
            return self.grid.moved_grades(a, b, cells, mask)
        return self._remembered("moved_grades", cells, a, b)

    def third_grades(self, a, b, third, cells, mask=None):
        if mask is not None:
            return self.grid.third_grades(a, b, third, cells, mask)
        return self._remembered("third_grades", cells, a, b, third)

    def moved(self, a, b, bury, compromise, cells, tie_weight=0.0, thirds=(None, None), mask=None):
        if mask is not None or compromise:
            return self.grid.moved(a, b, bury, compromise, cells, tie_weight, thirds, mask)
        # those who bury a and those who bury b, each in proportion to their share: remembered as if all did
        camps = zip(bury if isinstance(bury, tuple) else (bury, bury), ((1.0, 0.0), (0.0, 1.0)),
                    ((thirds[0], None), (None, thirds[1])))
        return sum(share * self._remembered("moved", cells, a, b, one, 0.0, tie_weight=tie_weight, thirds=third)
                   for share, one, third in camps if share)

    def __getattr__(self, name):
        return getattr(self.grid, name)


class Memo:
    """What the Winner subtrees of methods select and elect, by their repr and the voters
    they ran on (`context`: a configuration, sincerely or buried at one pair of frontrunners),
    so that a method shares the work of the subtrees it has in common with those before it:
    a genetic program's children keep most of their parents, an enumeration most of the
    smaller methods. The least recently used go once they take more than `limit` bytes.
    A child block runs on the voters its parent got (yeelab.build.blocks), so the context
    of the root names those of every subtree."""

    def __init__(self, limit: int = MEMO_BYTES):
        self.entries: OrderedDict = OrderedDict()
        self.limit, self.bytes, self.context = limit, 0, None
        self.hits = self.misses = 0

    def get(self, key, compute) -> tuple:
        full = (self.context, key)
        value = self.entries.get(full)
        if value is None:
            self.misses += 1
            value = tuple(np.array(part) for part in compute())
            self.entries[full] = value
            self.bytes += sum(part.nbytes for part in value)
            while self.bytes > self.limit and self.entries:
                self.bytes -= sum(part.nbytes for part in self.entries.popitem(last=False)[1])
        else:
            self.hits += 1
            self.entries.move_to_end(full)
        return tuple(part.copy() for part in value)  # the caller may change it in place


MEMO = Memo()  # of this process


@dataclass(frozen=True, eq=False)
class _Remembered(Winner):
    """A Winner whose select() and evaluate() go through a Memo."""

    inner: Winner
    key: str = field(repr=False)
    memo: Memo = field(repr=False)

    @property
    def seats(self):
        return self.inner.seats

    @property
    def needs(self):
        return self.inner.needs

    def select(self, voters):
        return self.memo.get(("select", self.key), lambda: self.inner.select(voters))

    def evaluate(self, voters):
        return self.memo.get(("evaluate", self.key), lambda: self.inner.evaluate(voters))

    def __repr__(self):
        return repr(self.inner)


@dataclass(frozen=True, eq=False)
class _RememberedCondition(Condition):
    """A Condition whose evaluate() goes through a Memo: CoarseTrim's has_winner sweeps
    every trim, and the children of a genetic program keep their parents' conditions."""

    inner: Condition
    key: str = field(repr=False)
    memo: Memo = field(repr=False)

    @property
    def needs(self):
        return self.inner.needs

    def evaluate(self, voters):
        return self.memo.get(("condition", self.key), lambda: self.inner.evaluate(voters))

    def __repr__(self):
        return repr(self.inner)


def remembering(block, memo: Memo):
    """The block with every Winner and Condition in it (and itself, if one) going through
    `memo`, by its repr."""
    key = repr(block)
    changes = {item.name: remembering(value, memo) for item in fields(block)
               if isinstance(value := getattr(block, item.name), Block)}
    if changes:  # a copy with the fields set, as the constructors of some (Highest) do not take them all
        block = copy(block)
        for name, value in changes.items():
            object.__setattr__(block, name, value)
    if isinstance(block, Winner):
        return _Remembered(block, key, memo)
    return _RememberedCondition(block, key, memo) if isinstance(block, Condition) else block


@dataclass
class Prepared:
    """A configuration on a grid: the cached voters, with every share of the grammar, and
    its scorer."""

    config: Config
    size: int
    voters: Voters
    scorer: Scorer
    _rows: dict = field(default_factory=dict, repr=False)  # of rows(): by the share

    @classmethod
    def of(cls, config: Config, size: int, bury: tuple = ()) -> "Prepared":
        """With `bury` (SHARES), the rows of those shares now, while the tables of the configuration's
        score ballots are still kept (shares.keep_ballots), and the voters without the
        ballots then: only rows of another share would need them, and what they hold takes
        60 MB a configuration."""
        voters = regions.voters(NEEDS, config.array, config.model, size)
        voters = replace(voters, ballots={key: MemoGrid(grid) for key, grid in voters.ballots.items()})
        prepared = cls(config, size, voters, Scorer(config, size))
        if bury:
            for share, _ in bury:
                prepared.rows(share)
            prepared.voters = replace(voters, ballots=None, cells=None)
        return prepared

    def named(self, poll) -> np.ndarray:
        """The two candidates (G, G, 2) that a poll names at every point, the lower index first."""
        chosen, _ = poll.select(restricted(self.voters, poll.needs))
        return np.stack([chosen.argmax(axis=-1), chosen.shape[-1] - 1 - chosen[..., ::-1].argmax(axis=-1)], axis=-1)

    @cached_property
    def frontrunners(self) -> np.ndarray:
        """Those of SCORE_POLL (elected)."""
        return self.named(SCORE_POLL)

    @cached_property
    def pushovers(self) -> np.ndarray:
        """The third candidate (G, G, 2) that the camp of each of `frontrunners` would help
        (strategic.pushed), -1 where there is none."""
        if self.config.n_candidates < 3:
            return np.full(self.frontrunners.shape, -1)
        totals, (a, b) = PUSHOVER.evaluate(self.voters), np.moveaxis(self.frontrunners, -1, 0)
        return np.stack([pushed(totals, self.voters.pairwise, *camps)[0] for camps in ((a, b), (b, a))], axis=-1)

    def voted(self, share: float, poll, *moves) -> Voters:
        """The voters of every point, in a row, with `share` of them voting as the two `moves`
        of a state (STATES) have it."""
        pairs, parts, points = self.named(poll), [], []
        alone = None if None not in moves else 1 - moves.index(None)  # the only camp that moves
        # the camp that helps its pushover or whose pushover the other one buries
        helping = next((camp for camp in (0, 1) if moves[camp] == PUSH or moves[1 - camp] == BOTH), None)
        pushovers = np.full(pairs.shape[:-1], -1) if helping is None else self.pushovers[..., helping]
        for pair in np.unique(pairs.reshape(-1, 2), axis=0).tolist():
            at = (pairs == pair).all(axis=-1)
            voters, third = self.voters.at(at), pushovers[at]  # every point of the pair at once, as MemoGrid remembers
            for c in np.unique(third).tolist():  # -1 where there is none: the camps only bury
                thirds = [{PUSH: (c, True), BOTH: (c, False)}.get(move) if c >= 0 else None for move in moves]
                moved = burying(voters, share, *pair, camp=None if alone is None else pair[alone],
                                thirds=tuple(thirds[::-1]))  # those who bury the second are the camp of the first
                parts.append(settled(moved).at(third == c))
                points.append(np.flatnonzero(at)[third == c])
        return joined(parts).at((np.argsort(np.concatenate(points)),))

    def rows(self, share: float) -> list[Voters]:
        """The voters of every point, in a row, with every share of the grammar, as they vote
        in each of STATES with `share` of them voting tactically, the score comparisons moved too
        (settled). The same for every method, so a Batch evaluates the methods on them."""
        if share not in self._rows:
            self._rows[share] = [in_a_row(self.voters), *(self.voted(share, *state) for state in STATES[1:])]
        return self._rows[share]

    def winners(self, method, shares: tuple = SHARES) -> dict[str, np.ndarray]:
        """{scenario: winner (shares, G, G)} of the blocks of scenarios() run on the voters, on
        their own where the cached ones lack a share they read: what a Batch gives of any
        method the grammar can build, slower."""
        blocks = [scenarios(method, share) for share, _ in shares]
        needs = frozenset().union(*(block.needs for block in blocks[0].values()))
        voters = (self.voters if needs <= NEEDS
                  else regions.voters(needs, self.config.array, self.config.model, self.size))
        return {name: np.stack([each[name].evaluate(restricted(voters, each[name].needs))[0] for each in blocks])
                for name in SCENARIOS}


def settled(voters: Voters) -> Voters:
    """Strategic voters with nothing left to move: their score comparisons moved now
    (Voters.compared, which moves them when a method asks), and without the ballots those
    came from and the voters they were before."""
    compared = voters.scored_pairwise and {key: voters.compared(key) for key in voters.scored_pairwise}
    return replace(voters, scored_pairwise=compared, frontrunners=None, bury=0.0, thirds=(None, None), compromise=0.0,
                   ballots=None, cells=None, sincere=None, points=None)


def in_a_row(voters: Voters) -> Voters:
    """The voters of a grid of points with the points in a row, (G, G, ...) to (G * G, ...),
    without the ballots of strategic voters."""
    points = len(voters.shape)

    def flat(values):
        if values is None:
            return None
        if isinstance(values, dict):
            return {key: flat(value) for key, value in values.items()}
        return values.reshape(-1, *values.shape[points:])

    return replace(voters, ballots=None, cells=None,
                   **{name: flat(getattr(voters, name))
                      for name in ("first", "pairwise", "probs", "unscored", "scored_pairwise", "graded")})


def joined(parts: list[Voters]) -> Voters:
    """Voters of points in a row, of the same candidates in number, one after another as the
    voters of one row of points. A method decides every point on its own, so it elects at
    each what it elects there alone. The rankings are those of any part, each once, and a
    part's voters have none of the others'."""
    def stacked(name):
        values = [getattr(part, name) for part in parts]
        if values[0] is None:
            return None
        if isinstance(values[0], dict):
            return {key: np.concatenate([value[key] for value in values]) for key in values[0]}
        return np.concatenate(values)

    changed = {name: stacked(name) for name in ("first", "pairwise", "unscored", "scored_pairwise", "graded")}
    if parts[0].probs is not None:
        column = {}  # of each ranking
        columns = [[column.setdefault(tuple(ranking), len(column)) for ranking in part.rankings.tolist()]
                   for part in parts]
        probs = np.zeros((sum(len(part.probs) for part in parts), len(column)), dtype=parts[0].probs.dtype)
        start = 0
        for part, own in zip(parts, columns):
            rows = probs[start:start + len(part.probs)]
            for k, c in enumerate(own):  # a ranking can be there twice: buried, it is another one's
                rows[:, c] += part.probs[:, k]
            start += len(part.probs)
        changed.update(rankings=np.array(list(column), dtype=parts[0].rankings.dtype), probs=probs)
    return replace(parts[0], **changed)


@dataclass
class _Group:
    """The configurations of a Batch with the same number of candidates: their voters in
    one row of points, those of all in each of STATES after another, and of each
    configuration its index among the prepared, where its points are among those of a
    state, and the shape of its grids, one of each share after another."""

    voters: Voters
    members: list[tuple[int, slice, tuple[int, ...]]]


class Batch:
    """Prepared configurations as a few rows of points, to evaluate a method on all of
    them in a few calls: most of the time of a method on the small grids of the search is
    not the arithmetic but calling it, hundreds of times for 20 configurations (each in
    every state of the voters, at every pair of frontrunners). The configurations with the
    same number of candidates are one group (joined), their voters in all the states of
    every share of `shares` (Prepared.rows) one row. A method decides each point on its own, so the winners are
    those of Prepared.winners."""

    _ids = count()
    _kept: dict = {}  # of(): by the configurations and the shares

    def __init__(self, prepared: list[Prepared], shares: tuple = SHARES):
        self.prepared, self.shares, self.key = list(prepared), shares, next(Batch._ids)
        by_size: dict[int, list[int]] = {}
        for index, p in enumerate(self.prepared):
            by_size.setdefault(p.config.n_candidates, []).append(index)
        self.groups = []
        for indices in by_size.values():
            members, start = [], 0
            for index in indices:
                shape = len(shares), *self.prepared[index].voters.shape
                members.append((index, slice(start, start + math.prod(shape)), shape))
                start += math.prod(shape)
            rows = [self.prepared[index].rows(share) for index in indices for share, _ in shares]
            voters = joined([row[state] for state in range(len(STATES)) for row in rows])
            sincere = math.prod(voters.shape) // len(STATES)  # the points of the first state, in the order of each
            voters = replace(voters, sincere=voters.at(slice(sincere)),
                             points=(np.tile(np.arange(sincere), len(STATES)),))
            self.groups.append(_Group(voters, members))
        for p in self.prepared:  # the groups hold them now
            for share, _ in shares:
                p._rows.pop(share, None)

    @classmethod
    def of(cls, prepared: list[Prepared], shares: tuple = SHARES) -> "Batch":
        """The batch of these configurations, made once (a few at most are kept)."""
        key = (tuple(id(p) for p in prepared), shares)
        batch = cls._kept.get(key)
        if batch is None:
            while len(cls._kept) >= 4:
                del cls._kept[next(iter(cls._kept))]
            batch = cls._kept[key] = cls(prepared, shares)  # holds the configurations, so their ids stay theirs
        return batch

    def states(self, method, memo: Memo = MEMO) -> list[np.ndarray]:
        """The winners (11, shares, G, G) of the method in each of STATES on every configuration,
        remembering the subtrees (Memo) by the group."""
        remembered = remembering(method, memo)
        out: list = [None] * len(self.prepared)
        for g, group in enumerate(self.groups):
            memo.context = (self.key, g)
            found = remembered.evaluate(group.voters)[0].reshape(len(STATES), -1)
            for index, span, shape in group.members:
                out[index] = found[:, span].reshape(len(STATES), *shape)
        return out

    def winners(self, method, memo: Memo = MEMO) -> list[dict[str, np.ndarray]]:
        """{scenario: winner (shares, G, G)} of SCENARIOS on every configuration, from the states
        where the cached voters have every share the method reads."""
        if not method.needs <= NEEDS:
            return [p.winners(method, self.shares) for p in self.prepared]
        return [dict(zip(SCENARIOS, elected(states, p.frontrunners)))
                for p, states in zip(self.prepared, self.states(method, memo))]

    def errors(self, method) -> dict[str, list[float]]:
        """{scenario: [relative error on each configuration, the weighed mean over the shares]}."""
        found = self.winners(method)
        return {name: [sum(weight * p.scorer.relative(each) for (_, weight), each in zip(self.shares, winners[name]))
                       for p, winners in zip(self.prepared, found)] for name in SCENARIOS}


def errors(method, prepared: list[Prepared], shares: tuple = SHARES) -> dict[str, list[float]]:
    """{scenario: [relative error on each configuration]}, from the Batch of the
    configurations, made with the first method, or before it by warm()."""
    return Batch.of(prepared, shares).errors(method)


def warm(prepared: list[Prepared]):
    """Makes the Batch of the configurations, so that the first method with a time limit
    does not pay for it."""
    Batch.of(prepared)


def trimmed(values, trim: float = TRIM) -> np.ndarray:
    """The indices of the values but the int(trim n) lowest and as many highest (as
    scipy.stats.trim_mean cuts)."""
    cut = int(trim * len(values))
    return np.argsort(values, kind="stable")[cut:len(values) - cut]


def weighed(scenario_errors: dict[str, list[float]]) -> np.ndarray:
    """The error of every configuration that J is the mean of: those of the scenarios by WEIGHTS."""
    return sum(weight * np.asarray(scenario_errors[name]) for name, weight in WEIGHTS.items())


def objective(method, scenario_errors: dict[str, list[float]]) -> dict:
    """J and its parts from errors(): the error of sincere voters, of both camps burying
    (the mean of the two polls) and of the answered tactics, each the mean over the
    configurations J keeps (trimmed: those of the TRIM lowest and highest weighed errors
    left out), so that J = both / 4 + 3/4 answered + NODE_COST size."""
    each = weighed(scenario_errors)
    kept = trimmed(each)
    mean = {name: float(np.mean(np.asarray(scenario_errors[name])[kept])) for name in SCENARIOS}
    size = complexity(method)
    return {"J": float(each[kept].mean()) + NODE_COST * size, "sincere": mean["sincere"],
            "both": (mean["both_first"] + mean["both_score"]) / 2, "answered": mean["answered"], "size": size}
