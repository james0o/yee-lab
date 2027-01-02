"""S, SJ, B and BJ: whether a group of voters helps itself where it alone gives every candidate
of a score ballot a different score, all others voting as today. They are no part of J: they
say how much a method tempts voters to tell everybody apart, not how good it is, 0 being ideal.

Every voter has two ballots, today's s (`score_ballot`, rounded, equal scores allowed) and the
distinct one t (score.DISTINCT, at most as many candidates as levels). At every point of the
focus region of a configuration (Scorer.core) w0 is the winner where all vote with s, and w_c
where the supporters of c, those closest to it, vote with t. Only those of them count who
have equal scores in s, as the others change nothing: share_c of the voters, d_c(e) their mean
distance to e, and that to the farthest candidate where no one wins. Over the points, by
their area, and the candidates c

    gain    sum share_c (d_c(w0) - d_c(w_c)) / sum share_c (mean_e d_c(e) - min_e d_c(e))
    helped  sum share_c [d_c(w_c) < d_c(w0)] / sum share_c, and harmed the same for >

    S       1000 times the trimmed mean of the gain over the configurations, as in J, no one burying
    B       log2(mean helped / mean harmed) over all configurations: in many no one is harmed
    SJ, BJ  the same under the burial of J: gain, helped and harmed in each scenario, the mean
            over SHARES of the voters, added up by WEIGHTS

The tactics are those of J (evaluate.STATES) on either ballot. The frontrunners and pushovers
are those of today's ballots in every case, and whether a tactic pays and is answered
(elected) is judged for each w_c anew."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix

from yeelab import score
from yeelab.build.methods import score_ballot
from yeelab.build.voters import FIRST, PAIRWISE, PROFILE, Ballots, Voters
from yeelab.margin import regions, shares

from yeesearch.configs import SETS, Config, _inside, random_configs
from yeesearch.evaluate import (SCENARIOS, SHARES, WEIGHTS, Batch, Memo, MemoGrid, Prepared, Scorer, elected,
                                restricted, scenarios, trimmed)
from yeesearch.pool import Workers, parse

TODAY = score_ballot.scored
SIZE = 24  # of the grid


def configurations(set_name: str | None = None) -> list[Config]:
    """Those of a set, or the test set and 228 new ones for None, that a distinct ballot has enough scores for."""
    every = SETS[set_name]() if set_name else SETS["test"]() + _inside(random_configs(7003, 280))[:240]
    return [config for config in every if config.n_candidates <= TODAY.levels]


def check(method):
    """ValueError unless the two ballots give every share the method reads."""
    for share in method.needs - {FIRST, PAIRWISE, PROFILE}:
        scored = getattr(share, "scored", share)
        if scored != TODAY and getattr(scored, "rule", None) != score.D21_ORDINAL:
            raise ValueError(f"only methods on {score_ballot!r}, rankings and D21 by rank can be measured, not one "
                             f"that reads {share}: {method!r}")
    if "SecondRound(" in repr(method):
        raise ValueError(f"methods with a second round of voting are not measured: {method!r}")


@dataclass
class _World(Prepared):
    """The configuration with other ballots, the frontrunners and pushovers those of `today`."""

    today: Prepared | None = None

    def named(self, poll) -> np.ndarray:
        return self.today.named(poll)

    @property
    def frontrunners(self) -> np.ndarray:
        return self.today.frontrunners

    @property
    def pushovers(self) -> np.ndarray:
        return self.today.pushovers


@dataclass(frozen=True, eq=False)
class _Counted(shares.ScoreGrid):
    """A score grid that counts the voters of every point by their ballot, not by their place, for
    many ballots of the same voters: `marked` has one rectangle for each kind of voter, who all
    mark one ballot, and `kinds` (points in a row, kinds) their shares."""

    marked: score.BallotTable | None = None
    kinds: np.ndarray | None = None

    @property
    def table(self) -> score.BallotTable:
        return self.marked

    def _at(self, short, pairs, cells, mask=None) -> np.ndarray:
        each = np.stack([short[pair][:, 0] for pair in pairs], axis=-1).astype(np.float64)
        return self.kinds[cells[:, 0] * len(self.medians) + cells[:, 1]] @ each


def counted(table: score.BallotTable, mass: np.ndarray) -> tuple[score.BallotTable, np.ndarray]:
    """The table with one rectangle for each different ballot and order of distance in it, and
    their shares (M * M, kinds) of the voters of every point, `mass` those of the voter grid's lines."""
    cells = len(table.start) - 1
    kinds, kind = np.unique(np.stack([table.codes, table.orders]), axis=1, return_inverse=True)
    parts = csr_matrix((table.weights, (kind.ravel(), np.repeat(np.arange(cells), np.diff(table.start)))),
                       shape=(kinds.shape[1], cells))
    found = np.concatenate([(parts @ np.einsum("x,my->xym", row, mass).reshape(cells, -1)).T for row in mass])
    count = len(kinds[0])
    return score.BallotTable((count, 1), np.arange(count + 1), *kinds, np.ones(count), table.candidates, table.top,
                             True), found


def marking(voters: Voters, grid: _Counted) -> Voters:
    """The voters where the score ballots TODAY are those of `grid`, all other shares as they are."""
    def summed(kind, tie_weight=0.0):
        short = np.moveaxis(score.tabulate(grid.table, kind, tie_weight)[..., 0], -1, 0).astype(np.float64)
        return (grid.kinds @ short.reshape(len(short), -1)).reshape(*voters.shape, *short.shape[1:])

    def changed(given, compute):
        return given and {key: compute(key) if getattr(key, "scored", key) == TODAY else value
                          for key, value in given.items()}

    return replace(
        voters, ballots=voters.ballots | {Ballots(TODAY): MemoGrid(grid)},
        unscored=changed(voters.unscored, lambda key: summed(score.UNSCORED) / grid.table.top),
        graded=changed(voters.graded, lambda key: summed(score.GRADES)),
        scored_pairwise=changed(voters.scored_pairwise, lambda key: summed(score.COMPARISONS, key.tie_weight)))


def _split(table: score.BallotTable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of a table of DISTINCT: the codes of the distinct ballots, those of today's, and the closest candidates."""
    bits = score.BITS * table.candidates
    return table.codes & ((1 << bits) - 1), table.codes >> bits, table.orders & score.MASK


def _winners(config: Config, methods: list, scorer: Scorer, table: score.BallotTable, mass: np.ndarray) -> np.ndarray:
    """(1 + candidates, methods, SCENARIOS, SHARES, points in a row): who wins where all mark today's
    ballot, and where the supporters of each candidate mark the distinct one."""
    size = len(mass) - 2
    read = frozenset().union(*(method.needs for method in methods))
    needs = frozenset().union(*(each.needs for method in methods for each in scenarios(method, 0.5).values()))
    voters = regions.voters(needs, config.array, config.model, size)
    kept = read | {share for share in needs if isinstance(share, Ballots)}
    if read & {FIRST, PAIRWISE}:
        kept |= {PROFILE}  # what moves them
    medians = regions.grid(size, config.model.pixels)[1]
    table, kinds = counted(table, mass)
    distinct, today, closest = _split(table)

    def world(c):  # the supporters of c mark the distinct ballot, for -1 no one does
        marked = table._replace(codes=np.where(closest == c, distinct, today))
        return marking(voters, _Counted(config.array, config.model, medians, TODAY.levels, power=TODAY.power,
                                        marked=marked, kinds=kinds))

    base, winners = Prepared(config, size, world(-1), scorer), []
    for c in range(-1, config.n_candidates):
        batch, memo = Batch([_World(config, size, restricted(world(c), kept), scorer, today=base)]), Memo()
        winners.append([elected(batch.states(method, memo)[0], base.frontrunners) for method in methods])
    return np.array(winners).reshape(len(winners), len(methods), len(SCENARIOS), len(SHARES), -1)


def measure(config: Config, methods: list, size: int = SIZE) -> np.ndarray:
    """(methods, 3, SCENARIOS): the gain, helped and harmed of each method, NaN where no voter has equal scores."""
    for method in methods:
        check(method)
    table = shares.ballots(config.array, config.model, TODAY.levels, score.DISTINCT, power=TODAY.power, by_order=True)
    lines, mass = shares._voter_grid(config.model, regions.grid(size, config.model.pixels)[1])
    scorer = Scorer(config, size)
    winners = _winners(config, methods, scorer, table, mass)

    distinct, today, closest = _split(table)
    middle = (lines[1:] + lines[:-1]) / 2
    away = np.hypot(middle[:, None, None] - config.array[:, 0], middle[None, :, None] - config.array[:, 1])
    cell = np.repeat(np.arange(len(table.start) - 1), np.diff(table.start))
    area = np.where(scorer.core, scorer.weight, 0).ravel()
    weights = np.array([weight for _, weight in SHARES])
    sums, possible, members = np.zeros((len(methods), 3, len(SCENARIOS))), 0.0, 0.0
    for c in range(config.n_candidates):
        part = table.weights * ((closest == c) & (distinct != today))  # who changes something has equal scores
        part = np.bincount(cell, part, len(table.start) - 1).reshape(table.shape)
        share = (mass @ part @ mass.T).ravel()
        far = np.stack([(mass @ (part * each) @ mass.T).ravel() for each in np.moveaxis(away, -1, 0)], axis=-1)
        possible += area @ (far.mean(axis=-1) - far.min(axis=-1))  # far is share_c d_c(e)
        members += area @ share
        far = np.concatenate([far, far.max(axis=-1, keepdims=True)], axis=-1)  # the last: no one wins
        before, after = (far[np.arange(len(far)), np.maximum(w, -1)] for w in (winners[0], winners[1 + c]))
        for k, each in enumerate((before - after, share * (after < before), share * (after > before))):
            sums[:, k] += each @ area @ weights
    with np.errstate(invalid="ignore"):
        return sums / np.array([possible, members, members])[:, None]


def summary(found: np.ndarray) -> dict[str, float]:
    """S, SJ, B and BJ of a method from what measure() gives for it on every configuration, (configurations,
    3, SCENARIOS), and the means of helped and harmed they are from, with a J under its burial."""
    found = found[np.isfinite(found).all(axis=(1, 2))]
    out = {}
    for case, weights in (("", [name == "sincere" for name in SCENARIOS]), ("J", list(WEIGHTS.values()))):
        gain, helped, harmed = (found @ np.array(weights, dtype=float)).T
        out |= {f"S{case}": 1000 * float(gain[trimmed(gain)].mean()), f"helped{case}": float(helped.mean()),
                f"harmed{case}": float(harmed.mean())}
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"B{case}"] = float(np.log2(helped.mean() / harmed.mean()))
    return out


def _measured(config: Config, sources: list[str], size: int) -> np.ndarray:
    return measure(config, [parse(source) for source in sources], size)


def measured(methods: list, configs: list[Config], size: int = SIZE, workers: int = 4) -> np.ndarray:
    """(configurations, methods, 3, SCENARIOS): measure() of every configuration, in worker processes."""
    for method in methods:
        check(method)
    pool = Workers(workers)
    try:
        sources = [repr(method) for method in methods]
        futures = [pool.pool.schedule(_measured, (config, sources, size)) for config in configs]
        return np.array([future.result() for future in futures])
    finally:
        pool.close(stop=True)
