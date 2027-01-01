"""The search of Conditionals over the library of primitive methods (yeesearch.primitives):
Conditional(c, A, B) for every condition c and every two primitives A != B, scored from
their maps without running a block, then a level deeper for the best of them.

The loss of a method at a point depends only on its winner there, but which points beyond the
focus region count depends on the whole method (metrics.extended_agreement). With the error of a
good method in its place it does not (Search.linear), so with l_X[p] the part
of J that the winner of X at the point p adds (p a point of a configuration in one of the
STATES of the voters where a share of them vote tactically: the weights of its scenario and of the
share (evaluate.SHARES) over the number of configurations, times what Search.linear has for
the winner),

    J(Conditional(c, A, B)) = NODE_COST (BLOCK + |c|) + f_c(A) + g_c(B)
    f_c(A) = sum_p c_p l_A[p] + NODE_COST |A - c|,  g_c(B) = sum_p (1 - c_p) l_B[p] + NODE_COST |B - c|

where |X| is the complexity of X and |X - c| that of what c does not have too: a method
pays for a block, and for what is inside it, once (complexity.pieces). The best two
primitives of a condition are the best A of f_c and the best B of g_c, and the sums
c . l_A of all conditions with all primitives are a matrix product: every condition with
every pair at once. What A and B share is taken off for the BEST of each (Search.run), and
what a part that repeats another with a change saves for the best of all (candidates).

That is exact but for the points beyond the focus region and the answered tactics: whether
one pays depends on whom the whole Conditional elects with it and without it, not on A
and B alone. The products share it out between the states
(Search.losses), and the best of them are scored exactly (Space.score).
The conditions, each true or false at every point in every state:

    elects  X elects someone (not a cycle), X a primitive
    above   Top or Lead of a Tally of the mean > t, at every threshold of the grammar
    same    X == Y, X and Y primitives; X != Y is the same with A and B swapped
    and     two of the best `above` and `same` conditions, each maybe negated (below,
            differ): with A and B swapped that is every & and | of them
    holds   with the coarse vocabulary, some trim of Coarse 3 or 6 elects the winner of X,
            X a primitive that is a leaf (grammar.coarse_probes); never negated in an &

The same products rank the Conditionals without the cost of their size too ("raw"), to
see whether a Conditional is better at all or only too large; and the primitives alone
are ranked too ("alone"), the best of them being new methods themselves. Two levels of
Conditionals of the best conditions, A1, A2 and B free, are searched apart (Nested): the
J of Conditional(c1, A1, Conditional(c2, A2, B)) is three sums apart as well. In the coarse
vocabulary longer chains are searched too, of one step repeated with a change (Chains).
The finals of every two primitives are ranked apart ("finals", yeesearch.finals).

J's mean is trimmed (evaluate.objective), which no sum over points is either: the search
sums over the configurations of middle difficulty (Search).

A method is a tree: a primitive's source, or ("if", condition, method, method); a
condition ("elects", method), ("above" | "below", measure, threshold), ("same" |
"differ", method, method) or ("and", condition, condition), the measure an index of
primitives.MEASURES; or ("holds", source of the condition), whose map the library has
apart from its primitives (Space.probes). Many Conditionals fit the training configurations by chance, so
the best of the training are scored on the validation set, and the best of those on the
test set by running their blocks (yeesearch.report)."""

import hashlib
import json
import re
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from yeelab.build import Conditional, ScoreComparisons, Unbeaten
from yeelab.build.blocks import CombinedCondition, Threshold, WinnerComparison

from yeesearch.complexity import NEST, UNIT, WORD, Part, after, complexity, pieces
from yeesearch.evaluate import (BURYING, NODE_COST, PIXEL_MEDIAN, SCENARIOS, SHARES, WEIGHTS, Scorer, elected,
                                objective, trimmed, weighed)
from yeesearch import configs, grammar
from yeesearch.finals import Finals, duels
from yeesearch.grammar import (COARSE_BALLOTS, COARSE_LEVELS, THRESHOLDS, TIE_WEIGHTS, anchored_library, coarse_leaves,
                               coarse_probes, from_block, plain_leaves)
from yeesearch.pool import parse
from yeesearch.primitives import MEASURES, MapStore, enumerated, found, known, shape

console = Console(width=150)
TRAIN_SET, TRAIN_SIZE = "wide", 16
VALIDATION_SET, VALIDATION_SIZE = "validation", 24
BLOCK = (WORD + 1) / UNIT  # the complexity of a Conditional, a comparison or an &: written, and one operation inside
COSTS = {"J": NODE_COST, "raw": 0.0}  # the rankings of Conditionals: by J, and without the cost of the size
RANKINGS = COSTS | {"alone": NODE_COST, "nested": NODE_COST, "nested_raw": 0.0,  # and the primitives alone, Nested
                    "chains": NODE_COST, "finals": NODE_COST}  # and Chains, in the coarse vocabulary, and the finals
# methods whose agreements with others go into Nested's conditions: burial moves neither fptp's first choices nor
# two_round's head-to-head of the frontrunners, and D20 is weak alone but may tell where others are right
AGREEING = ("fptp", "two_round", "d20")
NESTED_TOP, NESTED_EACH = 1400, 200  # conditions of Nested: the best of all, and of the agreements with each AGREEING
BATCH = 1024  # conditions in one matrix product
BEST = 6  # of f and of g of a condition, whose pairs are tried
KEEP = 4  # pairs of a condition kept
POOL = 50_000  # the best Conditionals kept over all conditions, of each ranking
LEVEL = 0.1  # of the items, the best ones, whose errors the sums over the points assume (Search.linear)
REFINED = 5000  # of them ordered by their very complexity, before the best are scored
CHAIN_SEEDS = 300  # best steps of each kind of condition whose families Chains takes
STEPS = 8  # of a chain at most
WIDTH, NEXT = 12, 4  # chains of a family grown at a time, and the steps tried after each
CHAINS_KEPT = 3  # chains of a family and a length kept
BASELINES = ("star", "minimax_score", "star_two_round", "mj", "gmj", "search_1", "search_2", "search_3", "search_4",
             "search_5", "search_6", "search_7", "search_7_1", "search_7_2", "search_7_3", "search_8", "search_9",
             "search_10", "search_11", "search_12", "d20")
EXTRA = ()  # methods of yeelab.build.methods outside the grammar taken as primitives (D20 is in it since 2026-10-28)

# ---------------------------------------------------------------- trees


def block(tree):
    """The yeelab block of a method or condition tree."""
    if isinstance(tree, str):
        return parse(tree)
    kind = tree[0]
    if kind == "if":
        return Conditional(block(tree[1]), block(tree[2]), block(tree[3]))
    if kind == "elects":
        return block(tree[1])
    if kind == "holds":
        return parse(tree[1])
    if kind in ("above", "below"):
        return Threshold(MEASURES[tree[1]], tree[2], above=kind == "above")
    if kind in ("same", "differ"):
        return WinnerComparison(block(tree[1]), block(tree[2]), equal=kind == "same")
    if kind == "and":
        return CombinedCondition(block(tree[1]), block(tree[2]), "and")
    raise ValueError(f"not a tree: {tree!r}")


def leaves(tree) -> list[str]:
    """The primitives a tree reads."""
    if isinstance(tree, str):
        return [tree]
    return [leaf for part in tree[1:] if isinstance(part, str | tuple) for leaf in leaves(part)]


def negated(condition):
    """The condition true where `condition` is false (`below` is `above`'s but where the
    measure equals the threshold)."""
    flip = {"above": "below", "below": "above", "same": "differ", "differ": "same"}
    return (flip[condition[0]], *condition[1:])


def signs(condition) -> tuple:
    """The condition and its negation, that of `holds` only itself (no block negates it)."""
    return (condition,) if condition[0] == "holds" else (condition, negated(condition))


def as_tree(value):
    """A tree back from JSON, where its tuples are lists."""
    return tuple(as_tree(part) for part in value) if isinstance(value, list) else value

# ---------------------------------------------------------------- a set's maps and losses


class Space:
    """The maps of methods on the configurations of a set: of the `items` (trees),
    (P, 11, K, R, G) int8, in each of evaluate.STATES, the grids (G, G) of every share of
    burying voters one below another (primitives.shape), and of MEASURES; and what each
    winner loses at every point (evaluate.Scorer), to score any tree of them."""

    def __init__(self, store: MapStore, items: list, maps: np.ndarray | None = None,
                 pixel_median: str = PIXEL_MEDIAN, probes: list[str] = (), alias: dict[str, str] | None = None):
        """`pixel_median`: where each point of the voter grid is drawn, which the maps do
        not depend on (evaluate.Scorer); `probes`: sources of conditions (primitives.Holds)
        whose maps the conditions `holds` read, not primitives themselves; `alias`: {a source:
        the item of the same maps} (distinct), which a tree may read too."""
        self.store, self.configs = store, store.configs
        self.pixel_median = pixel_median
        self.items = list(items)
        self.index = {item: k for k, item in enumerate(self.items)}
        self.index |= {source: self.index[item] for source, item in (alias or {}).items()}
        if maps is None:
            maps, ok = store.stacked(self.items)
            if not ok.all():
                raise ValueError(f"maps failed or missing: {[s for s, o in zip(self.items, ok) if not o][:3]}")
        self.maps = maps
        self.probes = list(probes)
        self.probe_index = {probe: k for k, probe in enumerate(self.probes)}
        self.probe_maps = np.zeros((0, *maps.shape[1:]), np.int8)
        if self.probes:
            self.probe_maps, ok = store.stacked(self.probes)
            if not ok.all():
                raise ValueError(f"maps failed or missing: {[s for s, o in zip(self.probes, ok) if not o][:3]}")
        self.measures, self.frontrunners = store.measures()
        self.scorers = [Scorer(config, store.grid, pixel_median) for config in self.configs]
        width = max(config.n_candidates for config in self.configs) + 1
        self.cycle = width - 1  # the column of the loss of a cycle
        # of the Scorers, at the points of the maps: (K, R, G, width) and (K, R, G)
        lost = np.zeros((len(self.scorers), *self.scorers[0].chance.shape, width))
        for k, scorer in enumerate(self.scorers):
            lost[k, ..., :scorer.lost.shape[-1] - 1], lost[k, ..., -1] = scorer.lost[..., :-1], scorer.lost[..., -1]
        chance, core = (np.array([getattr(scorer, name) for scorer in self.scorers]) for name in ("chance", "core"))
        self.lost, self.chance, self.core = (np.concatenate([each] * len(SHARES), axis=1)
                                             for each in (lost, chance, core))

    def extended(self, trees: list) -> "Space":
        """The space with more items, trees of its items."""
        new = [tree for tree in trees if tree not in self.index]
        maps = np.concatenate([self.maps, np.array([self.map_of(tree) for tree in new]).reshape(
            -1, *self.maps.shape[1:])])
        return Space(self.store, self.items + new, maps, self.pixel_median, self.probes)

    def winners(self, maps: np.ndarray) -> np.ndarray:
        """The winners (..., 5, K, R, G) in SCENARIOS of maps (..., 11, K, R, G)."""
        return np.moveaxis(elected(np.moveaxis(maps, -4, 0), self.frontrunners), 0, -4)

    def sums(self, maps: np.ndarray) -> np.ndarray:
        """Scorer.sums (..., 5, K, S, 2) of maps (..., 11, K, R, G), in each scenario, configuration and
        share of burying voters."""
        winners = self.winners(maps)
        by_share = winners.reshape(*winners.shape[:-2], len(SHARES), -1, winners.shape[-1])
        return np.stack([scorer.sums(by_share[..., k, :, :, :]) for k, scorer in enumerate(self.scorers)], axis=-3)

    def errors(self, maps: np.ndarray) -> np.ndarray:
        """The relative errors (..., 5, K) of maps (..., 11, K, R, G): Scorer.relative of
        each scenario and configuration, the weighed mean over the shares."""
        loss, chance = np.moveaxis(self.sums(maps), -1, 0)
        return loss / chance @ np.array([weight for _, weight in SHARES])

    @cached_property
    def blocks(self) -> list:
        """The blocks a condition can read: of the items, then MEASURES, then the probes."""
        return [block(item) for item in self.items] + list(MEASURES) + [parse(probe) for probe in self.probes]

    @cached_property
    def sizes(self) -> np.ndarray:
        """The complexity of every item."""
        return np.array([complexity(item) for item in self.blocks[:len(self.items)]])

    @cached_property
    def pieces(self) -> tuple[np.ndarray, np.ndarray]:
        """(which pieces (complexity.pieces) each of `blocks` has, and a last row of none,
        (R + 1, E) bool, what each piece costs (E,)); pieces that only occur together are one."""
        rows = [pieces(each) for each in self.blocks] + [{}]
        cost = {name: value for row in rows for name, value in row.items() if value}
        has = np.array([[name in row for name in cost] for row in rows])
        has, together = np.unique(has, axis=1, return_inverse=True)
        return has, np.bincount(together.ravel(), weights=list(cost.values())).astype(np.float32)

    @cached_property
    def rest(self) -> np.ndarray:
        """What each of `blocks` pays for beside its pieces, and that of none: its among= and
        nesting, less what its parts that repeat others save."""
        has, cost = self.pieces
        return np.append([complexity(each) for each in self.blocks], 0) - has @ cost

    @cached_property
    def shared(self) -> np.ndarray:
        """What every two items share, (P, P)."""
        has, cost = self.pieces
        items = has[:len(self.items)].astype(np.float32)
        return (items * cost) @ items.T

    def reads(self, condition) -> list[int]:
        """The rows of `blocks` of what a condition tree reads."""
        kind = condition[0]
        if kind == "holds":
            return [len(self.items) + len(MEASURES) + self.probe_index[condition[1]]]
        if kind in ("above", "below"):
            return [len(self.items) + condition[1]]
        if kind == "and":
            return self.reads(condition[1]) + self.reads(condition[2])
        return [self.index[item] for item in condition[1:]]

    def map_of(self, tree) -> np.ndarray:
        """The winners (11, K, R, G) of a method tree."""
        if tree in self.index:
            return self.maps[self.index[tree]]
        if tree in self.probe_index:
            return self.probe_maps[self.probe_index[tree]]
        if isinstance(tree, str):  # a final or a duel, no item: the store has its maps
            maps, ok = self.store.stacked([tree])
            if not ok[0]:
                raise ValueError(f"maps failed: {tree}")
            return maps[0]
        return np.where(self.mask_of(tree[1]), self.map_of(tree[2]), self.map_of(tree[3]))

    def mask_of(self, condition) -> np.ndarray:
        """Where (11, K, R, G) a condition tree is true."""
        kind = condition[0]
        if kind in ("elects", "holds"):
            return self.map_of(condition[1]) >= 0
        if kind in ("above", "below"):
            value = self.measures[condition[1]]
            return value > condition[2] if kind == "above" else value < condition[2]
        if kind in ("same", "differ"):
            same = self.map_of(condition[1]) == self.map_of(condition[2])
            return same if kind == "same" else ~same
        if kind == "and":
            return self.mask_of(condition[1]) & self.mask_of(condition[2])
        raise ValueError(f"not a condition: {condition!r}")

    def score(self, tree) -> dict:
        """evaluate.objective() of a method tree from the maps, with its errors on every
        configuration."""
        errors = dict(zip(SCENARIOS, self.errors(self.map_of(tree))))
        rounded = {name: each.round(6).tolist() for name, each in errors.items()}
        return objective(block(tree), errors) | {"errors": rounded}

    def behaviour(self, tree) -> bytes:
        return hashlib.blake2b(self.winners(self.map_of(tree)).tobytes(), digest_size=16).digest()

# ---------------------------------------------------------------- the library


def library(runs: Path, max_size: int, vocabulary: str | None = None) -> list[str]:
    """The sources of the primitives: the grammar enumerated, the known methods (and
    EXTRA, which the grammar cannot build), the best of the GP runs; with the `vocabulary`
    "plain", the leaves of the plain vocabulary; "anchored", the methods of the anchored one
    that need no Conditional (grammar.anchored_library); "coarse", the methods among the leaves
    of the coarse vocabulary (as restricted: with or without the extra ones) and the
    runoffs of each coarse ballot and tie weight among the candidates of every leaf
    `among` (a trimmed mean's draw or best), not those among two methods."""
    from yeelab.build.methods import METHODS

    if vocabulary == "plain":
        return list(plain_leaves())
    if vocabulary == "anchored":
        return list(anchored_library())
    if vocabulary == "coarse":
        leaves = {source: node for source, node in coarse_leaves().items() if node.rule in grammar.RULES}
        methods = [source for source, node in leaves.items() if "method" in grammar.RULES[node.rule].fills]
        runoffs = [repr(Unbeaten(ScoreComparisons(COARSE_BALLOTS[levels], tie_weight=weight), among=parse(source)))
                   for source, node in leaves.items() if "among" in grammar.RULES[node.rule].fills
                   for levels in COARSE_LEVELS for weight in TIE_WEIGHTS]
        return methods + runoffs
    extra = [repr(METHODS[name]) for name in EXTRA]
    return list(dict.fromkeys(enumerated(max_size) + list(known()) + extra + found(runs)))


def distinct(store: MapStore, sources: list[str]) -> tuple[list[str], dict[str, str]]:
    """The sources that compute on every configuration, of those with the same maps (in
    every state of the voters, everywhere) only the smallest; and {source left out: the
    one kept in its place}."""
    hashes = [hashlib.blake2b(digest_size=16) for _ in sources]  # of a configuration at a time: all at once
    for rows, maps in zip(store.rows, store.maps):  # would take as much memory as the store again
        for source, hashed in zip(sources, hashes):
            hashed.update(maps[max(rows[source], 0)])
    sizes = [complexity(parse(s)) for s in sources]
    order = sorted((k for k, source in enumerate(sources) if all(rows[source] >= 0 for rows in store.rows)),
                   key=lambda k: (sizes[k], len(sources[k]), sources[k]))
    kept, by_key, alias = [], {}, {}
    for k in order:
        key = hashes[k].digest()
        if key in by_key:
            alias[sources[k]] = by_key[key]
        else:
            by_key[key] = sources[k]
            kept.append(sources[k])
    return kept, alias

# ---------------------------------------------------------------- the search


@dataclass
class Pool:
    """The best Conditionals of a ranking: J (float32, before the exact score), J without the
    cost of the size, the condition (an index of the conditions searched) and the items A and B."""

    J: np.ndarray
    raw: np.ndarray
    condition: np.ndarray
    a: np.ndarray
    b: np.ndarray

    @classmethod
    def empty(cls):
        return cls(np.zeros(0, np.float32), np.zeros(0, np.float32), *(np.zeros(0, np.int64) for _ in range(3)))

    def taken(self, index) -> "Pool":
        return Pool(self.J[index], self.raw[index], self.condition[index], self.a[index], self.b[index])

    def merged(self, other: "Pool", limit: int = POOL) -> "Pool":
        joined = Pool(*(np.concatenate([getattr(self, name), getattr(other, name)])
                        for name in ("J", "raw", "condition", "a", "b")))
        return joined.taken(np.argpartition(joined.J, limit)[:limit]) if len(joined.J) > limit else joined

    def sorted(self) -> "Pool":
        return self.taken(np.argsort(self.J, kind="stable"))


class Search:
    """The items of a Space as the A and B of Conditionals, on the points of the STATES of
    the voters where they do not all lose alike (active): elsewhere every Conditional adds
    the same, `constant`.

    J's trimmed mean leaves out other configurations for every method, which no sum over
    the points can; the search sums over the configurations kept by their difficulty, the
    median error over the items (a method's best and worst configurations are mostly the
    easiest and the hardest for all). For that, for the points beyond the focus region (linear)
    and for the answered tactics (losses), the best of the search are scored exactly (Space.score)."""

    def __init__(self, space: Space):
        self.space = space
        batches = [slice(start, start + 128) for start in range(0, len(space.items), 128)]
        sums = np.concatenate([space.sums(space.maps[batch]) for batch in batches])
        weights = [WEIGHTS[name] for name in SCENARIOS]
        errors = np.einsum("pskb,s,b->pk", sums[..., 0] / sums[..., 1], weights, [weight for _, weight in SHARES])
        self.J = np.array([each[trimmed(each)].mean() for each in errors]) + NODE_COST * space.sizes  # of each item
        self.unit = self.linear(sums[np.argsort(self.J, kind="stable")[:max(1, int(LEVEL * len(self.J)))]])
        low, high = np.inf, -np.inf
        for batch in batches:
            lost = self.losses(space.maps[batch])
            low, high = np.minimum(low, lost.min(axis=0)), np.maximum(high, lost.max(axis=0))
        self.difficulty = np.median(errors, axis=0)
        kept = trimmed(self.difficulty)
        self.share = np.zeros((len(space.configs), 1, 1))  # of each configuration in the mean
        self.share[kept] = 1 / len(kept)
        self.active = ((low != high) & (self.share > 0)).reshape(-1)
        self.columns = np.flatnonzero(self.active)
        self.constant = float((low * self.share).reshape(-1)[~self.active].sum())
        self.L = np.empty((len(space.items), len(self.columns)), dtype=np.float32)
        for batch in batches:
            lost = self.losses(space.maps[batch]) * self.share
            self.L[batch] = lost.reshape(len(lost), -1)[:, self.columns]
        self.total = self.L.sum(axis=1, dtype=np.float64).astype(np.float32)
        self.flat = self.read(space.maps)
        self.measures = self.read(space.measures)
        self.probe_flat = self.read(space.probe_maps)

    def read(self, maps: np.ndarray) -> np.ndarray:
        """Maps or measures (P, 11, K, R, G) on the active points."""
        return np.ascontiguousarray(maps.reshape(len(maps), self.active.size)[:, self.columns])

    def linear(self, sums: np.ndarray) -> np.ndarray:
        """What each winner adds to the relative error at every point, (5, K, R, G, width) in SCENARIOS, for
        methods about as good as the best, those of `sums` (Space.sums). The error e is the level at which
        F = (loss - e chance) of the focus region + the sum of max(loss - e chance, 0) beyond it is 0
        (metrics.extended). F at another level l is a sum over the points, and e is about l + F / N, N what a
        random winner loses on the points that count at l: a step of Newton's, exact for a method of the
        error l. l and N are those of the median of the best methods, in each scenario,
        configuration and share. Of the focus region the sum of loss / N + l chance (1 / region - 1 / N) is
        l + F / N there, `region` what a random winner loses in it."""
        space, each = self.space, sums[..., 0] / sums[..., 1]
        median = np.argsort(each, axis=0, kind="stable")[(len(each) - 1) // 2][None]
        side = space.chance.shape[1] // len(SHARES)  # the points of a share, one below another

        def rows(values):  # (5, K, S) at each point, (5, K, R, 1, 1)
            return np.repeat(values, side, axis=-1)[..., None, None]

        level, counted = (rows(np.take_along_axis(of, median, axis=0)[0]) for of in (each, sums[..., 1]))
        region = np.array([(scorer.chance * scorer.core).sum() for scorer in space.scorers])[:, None, None, None]
        chance, share = space.chance[..., None], np.repeat([weight for _, weight in SHARES], side)[:, None, None]
        return share * np.where(space.core[..., None],
                                space.lost / counted + level * chance * (1 / region - 1 / counted),
                                np.maximum(space.lost - level * chance, 0) / counted)

    def losses(self, maps: np.ndarray) -> np.ndarray:
        """What methods of maps (P, 11, K, R, G) add to the weighed error of their
        configuration at every point, by the state of the voters. The answered tactics are of
        several states: what the sincere winner loses is of the sincere votes, and what the
        tactic that pays makes worse of the votes where the camp that gains by it buries alone,
        or helps a pushover alone if it does not win by burying, where a condition may no longer
        hold. What it makes better stays with the sincere votes: else a Conditional would be
        credited with the tactics against a bad method without paying for that method's sincere
        winner. Those who answer add nothing."""
        winners = self.space.winners(maps)
        index = np.where(winners < 0, self.space.cycle, winners).astype(np.intp)
        k, i, j = np.ogrid[tuple(slice(size) for size in winners.shape[2:])]
        alone, both_first, both_score, answered = (self.unit[s][k, i, j, index[:, s]] for s in range(4))
        sincere = self.unit[3][k, i, j, index[:, 0]]  # as part of the answered tactics
        worse = np.maximum(answered - sincere, 0)
        lost = np.zeros(maps.shape)
        lost[:, 0] = WEIGHTS["sincere"] * alone + WEIGHTS["answered"] * (answered - worse)
        lost[:, 1], lost[:, 2] = WEIGHTS["both_first"] * both_first, WEIGHTS["both_score"] * both_score
        for camp in (0, 1):  # the one whose frontrunner wins by the tactic
            mine = self.space.frontrunners[..., camp]
            gains = winners[:, 0] == self.space.frontrunners[..., 1 - camp]
            buries = maps[:, 3 + camp] == mine
            lost[:, 3 + camp] = WEIGHTS["answered"] * np.where(gains & buries, worse, 0)
            lost[:, 7 + camp] = WEIGHTS["answered"] * np.where(gains & ~buries, worse, 0)
        return lost

    def mask(self, condition) -> np.ndarray:
        """Where on the active points a condition tree is true."""
        kind = condition[0]
        if kind == "elects":
            return self.flat[self.space.index[condition[1]]] >= 0
        if kind == "holds":
            return self.probe_flat[self.space.probe_index[condition[1]]] >= 0
        if kind in ("same", "differ"):
            same = self.flat[self.space.index[condition[1]]] == self.flat[self.space.index[condition[2]]]
            return same if kind == "same" else ~same
        if kind in ("above", "below"):
            value = self.measures[condition[1]]
            return value > condition[2] if kind == "above" else value < condition[2]
        return self.mask(condition[1]) & self.mask(condition[2])

    def run(self, conditions, log=None, label: str = "") -> tuple[dict[str, Pool], np.ndarray]:
        """The best Conditionals of the conditions (a Conditions) over every two items
        A != B, of each ranking of COSTS, by the matrix product, BATCH conditions at a
        time; and the best J of every condition."""
        count = len(self.space.items)
        top = min(BEST, count)
        has, piece_cost = self.space.pieces
        items = has[:count].astype(np.float32)
        pools = {name: Pool.empty() for name in COSTS}
        best = np.full(len(conditions), np.inf)
        start = time.perf_counter()
        for first in range(0, len(conditions), BATCH):
            index = np.arange(first, min(first + BATCH, len(conditions)))
            M = conditions.masks(index).astype(np.float32) @ self.L.T  # each item's loss on the true points
            new = ~conditions.has(index) * piece_cost  # what each piece costs where the condition has it not
            sizes = (self.space.rest[:count] + new @ items.T).astype(np.float32)  # of each item, without the shared
            for name, cost in COSTS.items():
                f = M + cost * sizes
                g = self.total - M + cost * sizes
                fa = np.argpartition(f, top - 1, axis=1)[:, :top]
                gb = np.argpartition(g, top - 1, axis=1)[:, :top]
                J = np.take_along_axis(f, fa, axis=1)[:, :, None] + np.take_along_axis(g, gb, axis=1)[:, None, :]
                if cost:  # what A and B share and the condition has not is paid for once
                    J -= cost * ((items[fa] * new[:, None, :]) @ items[gb].transpose(0, 2, 1))
                J[fa[:, :, None] == gb[:, None, :]] = np.inf
                J = J.reshape(len(index), -1) + (self.constant + cost * (BLOCK + conditions.sizes[index]))[:, None]
                keep = np.argsort(J, axis=1)[:, :KEEP]
                values = np.take_along_axis(J, keep, axis=1)
                if name == "J":
                    best[index] = values[:, 0]
                a = np.take_along_axis(fa, keep // top, axis=1)
                b = np.take_along_axis(gb, keep % top, axis=1)
                raw = (self.constant + np.take_along_axis(M, a, axis=1) + self.total[b]
                       - np.take_along_axis(M, b, axis=1))
                finite = np.isfinite(values)
                rows = np.broadcast_to(index[:, None], values.shape)
                pools[name] = pools[name].merged(Pool(values[finite], raw[finite], rows[finite], a[finite], b[finite]))
            if log is not None and ((first // BATCH) % 100 == 0 or first + BATCH >= len(conditions)):
                done = index[-1] + 1
                elapsed = time.perf_counter() - start
                log(f"  {label}: {done}/{len(conditions)} conditions, {elapsed:.0f} s, about "
                    f"{elapsed / done * (len(conditions) - done):.0f} s to go, best J {np.min(best[:done]):.5f}")
        return {name: pool.sorted() for name, pool in pools.items()}, best

# ---------------------------------------------------------------- conditions


def joins(condition) -> int:
    """The blocks of a condition tree beside those it reads."""
    kind = condition[0]
    return 0 if kind in ("elects", "holds") else 1 + sum(joins(part) for part in condition[1:]) if kind == "and" else 1


class Conditions:
    """A list of condition trees with the rows of Space.blocks they read (N, 4), padded with that of
    none, their sizes (complexities) and masks on the active points of a Search, by index."""

    def __init__(self, search: Search, trees: list, rows=None, sizes=None):
        self.search, self.trees, self.rows, self.sizes = search, list(trees), rows, sizes
        if rows is None:
            space = search.space
            self.rows = np.array([(space.reads(tree) + 4 * [-1])[:4] for tree in self.trees], np.int32).reshape(-1, 4)
            self.sizes = BLOCK * np.array([joins(tree) for tree in self.trees]) + space.rest[self.rows].sum(axis=1)
            for first in range(0, len(self), 4 * BATCH):
                part = np.arange(first, min(first + 4 * BATCH, len(self)))
                self.sizes[part] += self.has(part) @ space.pieces[1]

    def __len__(self):
        return len(self.trees)

    def __getitem__(self, k):
        return self.trees[k]

    def masks(self, index) -> np.ndarray:
        return np.array([self.search.mask(self.trees[k]) for k in index]).reshape(len(index), -1)

    def has(self, index) -> np.ndarray:
        """Which pieces (Space.pieces) the conditions have, (B, E) bool."""
        return self.search.space.pieces[0][self.rows[index]].any(axis=1)

    def unique(self) -> "Conditions":
        """Of the conditions alike on the active points only the simplest, and none true
        or false everywhere there (its Conditional is one of its branches, larger)."""
        return self.subset(_unique(self, self.sizes))

    def subset(self, kept) -> "Conditions":
        return Conditions(self.search, [self.trees[k] for k in kept], self.rows[kept], self.sizes[kept])

    def tree(self, condition: int, a: int, b: int):
        """The Conditional of a condition and two items."""
        items = self.search.space.items
        return "if", self[condition], items[a], items[b]


class SamePairs(Conditions):
    """The conditions X == Y of every two items, of a complexity of at most `max_size` (None:
    any), built a batch at a time: there are millions."""

    def __init__(self, search: Search, max_size: float | None = None, pairs: np.ndarray | None = None):
        sizes, shared = search.space.sizes, search.space.shared
        if pairs is None:
            order = np.argsort(sizes, kind="stable")
            parts = []
            for i, x in enumerate(order):
                ys = order[i + 1:]
                if max_size is not None:
                    ys = ys[BLOCK + sizes[x] + sizes[ys] - shared[x, ys] <= max_size]
                parts.append(np.column_stack([np.full(len(ys), x), ys]))
            pairs = np.concatenate(parts).astype(np.int32) if parts else np.zeros((0, 2), np.int32)
        self.search, self.max_size, self.pairs = search, max_size, pairs
        self.rows, (x, y) = pairs, pairs.T
        self.sizes = BLOCK + sizes[x] + sizes[y] - shared[x, y]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        items = self.search.space.items
        return "same", items[self.pairs[k, 0]], items[self.pairs[k, 1]]

    @property
    def trees(self):
        return [self[k] for k in range(len(self))]

    def masks(self, index) -> np.ndarray:
        flat = self.search.flat
        return flat[self.pairs[index, 0]] == flat[self.pairs[index, 1]]

    def subset(self, kept) -> "SamePairs":
        return SamePairs(self.search, self.max_size, self.pairs[kept])


def _unique(conditions: Conditions, sizes: np.ndarray) -> list[int]:
    order = np.argsort(sizes, kind="stable")
    kept, seen = [], set()
    for first in range(0, len(order), 4096):
        part = order[first:first + 4096]
        masks = conditions.masks(part)
        counts = masks.sum(axis=1)
        packed = np.packbits(masks, axis=1)
        for row, k in enumerate(part):
            if 0 < counts[row] < masks.shape[1]:
                key = hashlib.blake2b(packed[row].tobytes(), digest_size=16).digest()
                if key not in seen:
                    seen.add(key)
                    kept.append(int(k))
    return sorted(kept)


def simple(search: Search) -> Conditions:
    """The conditions `elects` of every item, `above` of every measure the grammar has
    and threshold, and `holds` of every probe of the space."""
    items = search.space.items
    measures = [m for m, measure in enumerate(MEASURES) if from_block(measure, "measure") is not None]
    trees = [("elects", item) for item in items] + [("above", m, t) for m in measures for t in THRESHOLDS]
    trees += [("holds", probe) for probe in search.space.probes]
    return Conditions(search, trees)


def combined(search: Search, best: list) -> Conditions:
    """c1 & c2 of every two of the conditions `best` (above and same), each maybe
    negated: with A and B swapped, every & and | of them."""
    trees = []
    for i, first in enumerate(best):
        for second in best[i + 1:]:
            for one in signs(first):
                for other in signs(second):
                    trees.append(("and", one, other))
    return Conditions(search, trees)


class Nested:
    """Conditional(c1, A1, Conditional(c2, A2, B)) of every two conditions c1 != c2 of a
    Conditions and the best items A1, A2 != B for them. J is the sum of c1 . l_A1, (not c1
    and c2) . l_A2 and (not c1 and not c2) . l_B with the costs, each of one item, so one
    matrix product a pair of conditions gives the best of all three: the last is not c1 .
    l_B, of the condition alone, less the second. They are chosen by what they cost beside the
    conditions, and then charged together."""

    def __init__(self, conditions: Conditions):
        self.conditions, self.search = conditions, conditions.search
        first, second = np.meshgrid(np.arange(len(conditions)), np.arange(len(conditions)), indexing="ij")
        apart = first != second
        self.pairs = np.column_stack([first[apart], second[apart]])

    def __len__(self):
        return len(self.pairs)

    def tree(self, row: int, a: int, b: int):
        """The tree of a pair, A1 = a and A2, B = divmod(b, the number of items)."""
        items = self.search.space.items
        i, j = self.pairs[row]
        a2, b2 = divmod(b, len(items))
        return "if", self.conditions[int(i)], items[a], ("if", self.conditions[int(j)], items[a2], items[b2])

    def run(self, log=None) -> dict[str, Pool]:
        """The best of each pair of conditions, of each ranking of COSTS, BATCH pairs at a time."""
        search = self.search
        L, count, each = search.L, len(search.space.items), np.arange(len(self.conditions))
        masks, has = self.conditions.masks(each), self.conditions.has(each)
        true = masks.astype(np.float32) @ L.T  # (C, P): c . l of every item
        false = search.total[None, :] - true
        every, piece_cost = search.space.pieces
        items, rest_cost = every[:count].astype(np.float32), search.space.rest[:count].astype(np.float32)
        own = self.conditions.sizes - has @ piece_cost  # of each condition, what it pays for beside its pieces
        first_item = {name: (true + cost * (rest_cost + (~has * piece_cost) @ items.T)).argmin(axis=1)
                      for name, cost in COSTS.items()}
        pools = {name: Pool.empty() for name in COSTS}
        start, best = time.perf_counter(), np.inf
        for begin in range(0, len(self), BATCH):
            index = np.arange(begin, min(begin + BATCH, len(self)))
            i, j = self.pairs[index].T
            second = (~masks[i] & masks[j]).astype(np.float32) @ L.T  # (not c1 and c2) . l
            rest = false[i] - second  # (not c1 and not c2) . l
            both = has[i] | has[j]
            sizes = rest_cost + (~both * piece_cost) @ items.T  # of each item, without what the conditions have
            for name, cost in COSTS.items():
                f2, f3 = second + cost * sizes, rest + cost * sizes
                o2, o3 = np.argpartition(f2, 1, axis=1)[:, :2], np.argpartition(f3, 1, axis=1)[:, :2]
                v2, v3 = np.take_along_axis(f2, o2, axis=1), np.take_along_axis(f3, o3, axis=1)
                alike = o2[:, 0] == o3[:, 0]  # A2 == B: one of them the second best
                other2, other3 = v2[:, 1] + v3[:, 0], v2[:, 0] + v3[:, 1]
                a2 = np.where(alike & (other2 < other3), o2[:, 1], o2[:, 0])
                b = np.where(alike & (other2 >= other3), o3[:, 1], o3[:, 0])
                a1, row = first_item[name][i], np.arange(len(index))
                raw = search.constant + true[i, a1] + second[row, a2] + rest[row, b]
                shared = (both | every[a1] | every[a2] | every[b]) @ piece_cost
                size = own[i] + own[j] + rest_cost[a1] + rest_cost[a2] + rest_cost[b] + shared
                J = raw + cost * (2 * BLOCK + NEST * WORD / UNIT + size)
                if name == "J":
                    best = min(best, float(J.min()))
                pools[name] = pools[name].merged(Pool(J.astype(np.float32), raw.astype(np.float32), index, a1,
                                                      a2 * count + b))
            if log is not None and ((begin // BATCH) % 300 == 0 or begin + BATCH >= len(self)):
                done, elapsed = index[-1] + 1, time.perf_counter() - start
                log(f"  nested: {done}/{len(self)}, {elapsed:.0f} s, about {elapsed / done * (len(self) - done):.0f} s "
                    f"to go, best J {best:.5f}")
        return {name: pool.sorted() for name, pool in pools.items()}


def nested_conditions(search: Search, stages: dict, alias: dict) -> Conditions:
    """The conditions of Nested: the NESTED_TOP best of the stages and the NESTED_EACH best
    agreements X == Y of every method of AGREEING, alike on the active points only once."""
    from yeelab.build.methods import METHODS

    trees = _best_conditions(stages, NESTED_TOP)
    same, _, best = stages["same"]
    for name in AGREEING:
        k = search.space.index.get(alias.get(repr(METHODS[name]), repr(METHODS[name])))
        if k is None:  # not in the library (D20 in the coarse vocabulary without extra)
            continue
        mine = np.flatnonzero((same.pairs == k).any(axis=1))
        trees += [same[int(m)] for m in mine[np.argsort(best[mine], kind="stable")[:NESTED_EACH]]]
    trees = list(dict.fromkeys(trees))
    return Conditions(search, trees).unique()


class Chains:
    """Chains of one step repeated, Conditional(c1, A1, Conditional(c2, A2, ... B)), where every
    step (c, A) is the first with one change: another method in the place of one of its methods,
    wherever it occurs in the step, or another number of groups or trim of Coarse. Such a chain
    is one step and a list (yeesearch.complexity), so it is not held to two levels as Nested.

    A family is the steps that are one change apart: every X of "where FPTP elects whom X does,
    X, else ...". The families are those of the agreements (F == X -> X) of all the items, and
    of the steps of the best Conditionals. The chain of a family grows from its best first
    steps, WIDTH of them at a time, by the step that lowers J the most before what is elected at
    last, which is then chosen again: J is a sum over the steps, as of Nested."""

    def __init__(self, search: Search, stages: dict):
        self.search, self.trees = search, []
        self.parts = [Part.of(each) for each in search.space.blocks[:len(search.space.items)]]
        self.families = self._families(stages)

    def tree(self, row: int, a: int = 0, b: int = 0):
        return self.trees[row]

    def _families(self, stages: dict) -> list[tuple[list, list[int] | None]]:
        """[(the steps, the item put into each, None where a number changes)], each family once."""
        items, index = self.search.space.items, self.search.space.index
        seeds = [step for stage in stages.values() for step in _steps(stage, CHAIN_SEEDS)]
        templates = [("if", ("same", other, HOLE), HOLE) for other in items]
        templates += [("if", ("same", HOLE, other), other) for other in items]
        templates += [put(step, hole, HOLE) for step in seeds for hole in dict.fromkeys(leaves(step)) if hole in index]
        out = []
        for template in dict.fromkeys(templates):
            filled = [(self._known(put(template, HOLE, item)), k) for k, item in enumerate(items)]
            out.append(tuple(zip(*((step, k) for step, k in filled if step is not None))))
        numbers = {}
        for family in (family for step in seeds for family in _numbers(step)):
            family = [step for step in map(self._known, family) if step is not None]
            numbers.setdefault(frozenset(family), family)
        return out + [(family, None) for family in numbers.values()]

    def _known(self, step):
        """The step as the space has the maps of all it reads, the trim of two groups, which changes nothing, left
        out; None where it has not."""
        space = self.search.space
        for each in (step, as_tree(json.loads(re.sub(r"(levels=2\)), trim=\d+", r"\1", json.dumps(step))))):
            if all(leaf in space.index or leaf in space.probe_index for leaf in leaves(each)):
                return each
        return None

    @cached_property
    def swapped(self) -> np.ndarray:
        """What every item costs in the place of every other one, (P, P)."""
        return np.array([[after(new, old) for new in self.parts] for old in self.parts], np.float32)

    def run(self, log=None) -> Pool:
        """The best chains of every family, of each length from 2 to STEPS."""
        found, start = [], time.perf_counter()
        for k, (steps, items) in enumerate(self.families):
            found += self._grown(steps, items)
            if log is not None and (k % 500 == 0 or k + 1 == len(self.families)):
                elapsed = time.perf_counter() - start
                log(f"  chains: {k + 1}/{len(self.families)} families, {elapsed:.0f} s, about "
                    f"{elapsed / (k + 1) * (len(self.families) - k - 1):.0f} s to go, best J "
                    f"{min((J for J, _, _ in found), default=np.inf):.5f}")
        self.trees = [tree for _, _, tree in found]
        rows = np.arange(len(found))
        return Pool(np.array([J for J, _, _ in found], np.float32), np.array([raw for _, raw, _ in found], np.float32),
                    rows, np.zeros_like(rows), np.zeros_like(rows)).sorted()

    def _grown(self, steps: list, items: list[int] | None) -> list[tuple[float, float, object]]:
        """[(J, J without the cost of the size, tree)] of the best chains of the steps of a family."""
        search, space = self.search, self.search.space
        masks = np.array([search.mask(condition) for _, condition, _ in steps])
        useful = np.flatnonzero(masks.any(axis=1) & ~masks.all(axis=1))
        if len(useful) < 2:
            return []
        steps, masks = [steps[k] for k in useful], masks[useful].astype(np.float32)
        wins = np.array([space.index[item] for _, _, item in steps])
        lost = masks * search.L[wins]
        if items is None:
            swapped = np.full((len(steps), len(steps)), WORD / UNIT, np.float32)
        else:
            mine = np.array(items)[useful]
            swapped = self.swapped[np.ix_(mine, mine)]
        has, piece_cost = space.pieces
        rows = [space.reads(condition) + [space.index[item]] for _, condition, item in steps]
        own = np.array([has[each].any(axis=0) @ piece_cost + space.rest[each].sum() for each in rows], np.float32)
        own += BLOCK * (1 + joins(steps[0][1]))  # what the first step costs
        shared = has[rows[0]].any(axis=0)
        last = (space.rest[:len(space.items)] + (~shared * piece_cost) @ has[:len(space.items)].T).astype(np.float32)

        def ended(left, before, size):
            """The states of what is `left` to the last method, chosen here, the best WIDTH first."""
            tail = left @ search.L.T
            at = (tail + NODE_COST * last).argmin(axis=1)
            raw = before + tail[np.arange(len(left)), at]
            J = raw + NODE_COST * (size + last[at])
            _, once = np.unique(np.round(raw, 7), return_index=True)  # chains that elect alike
            order = once[np.argsort(J[once], kind="stable")][:WIDTH]
            return order, at[order], raw[order], J[order]

        before = lost.sum(axis=1)
        order, at, raw, J = ended(1 - masks, before, own)
        chains, left, before, size = [(int(k),) for k in order], 1 - masks[order], before[order], own[order]
        out = []
        for _ in range(2, STEPS + 1):
            gain = left @ lost.T - (left * search.L[at]) @ masks.T  # of each step before the last method
            more = np.array([swapped[list(chain)].min(axis=0) for chain in chains])
            gain += NODE_COST * more
            for row, chain in enumerate(chains):
                gain[row, list(chain)] = np.inf
            picks = np.argpartition(gain, min(NEXT, gain.shape[1]) - 1, axis=1)[:, :NEXT]
            pairs = [(row, int(k)) for row in range(len(chains)) for k in picks[row] if np.isfinite(gain[row, k])]
            if not pairs:
                break
            row, k = np.array(pairs).T
            after_ = left[row] * (1 - masks[k])
            before = before[row] + (left[row] * lost[k]).sum(axis=1)
            size = size[row] + more[row, k]
            order, at, raw, J = ended(after_, before, size)
            chains = [(*chains[row[each]], int(k[each])) for each in order]
            left, before, size = after_[order], before[order], size[order]
            for each in range(min(CHAINS_KEPT, len(chains))):
                tree = space.items[at[each]]
                for step in reversed(chains[each]):
                    tree = (*steps[step], tree)
                out.append((float(J[each] + search.constant), float(raw[each] + search.constant), tree))
        return out


HOLE = "?"  # the method of a step of a family that changes


def put(tree, old: str, new: str):
    """The tree with the method `new` in the place of `old`, also in a condition `holds`."""
    if isinstance(tree, str):
        return new if tree == old else tree
    if tree[0] == "holds":
        return "holds", tree[1].replace(old, new)
    return tuple(put(part, old, new) if isinstance(part, str | tuple) and k else part for k, part in enumerate(tree))


def _numbers(step):
    """The families of a step by a number of Coarse: for each number of groups and trim in it every other one,
    wherever it occurs."""
    text = json.dumps(step)
    for name, values in (("levels", COARSE_LEVELS), ("trim", grammar.TRIMS)):
        for value in sorted(set(re.findall(rf"\b{name}=(\d+)", text))):
            yield [as_tree(json.loads(re.sub(rf"\b{name}={value}\b", f"{name}={each}", text)
                                      .replace(", trim=0)", ")"))) for each in values]


def _steps(stage: tuple, count: int) -> list:
    """The `count` best steps ("if", condition, item) of the Conditionals of a stage, a comparison's both ways."""
    conditions, pools, _ = stage
    pool, items, out = pools["J"], conditions.search.space.items, {}
    for condition, a, b in zip(pool.condition, pool.a, pool.b):
        tree = conditions[int(condition)]
        out.setdefault(("if", tree, items[a]), None)
        if tree[0] in ("same", "differ"):
            out.setdefault(("if", negated(tree), items[b]), None)
        if len(out) >= count:
            break
    return list(out)


# ---------------------------------------------------------------- the run


def _json(value):
    if isinstance(value, tuple):
        return [_json(part) for part in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def candidates(space: Space, conditions: Conditions, pool: Pool, count: int, cost: float) -> list[dict]:
    """The `count` best Conditionals of a pool, scored exactly, of those alike on every
    point of every scenario only the best, by J with the cost `cost` of a unit of complexity.
    The pool's J does not take off what a part that repeats another with a change saves: the
    first REFINED are ordered by their very complexity. Nor is it exact for the answered tactics
    (Search), so ten times `count` are scored."""
    def tree_of(k: int):
        return conditions.tree(int(pool.condition[k]), int(pool.a[k]), int(pool.b[k]))

    out, seen, order = [], set(), np.arange(len(pool.J))
    if cost:
        sizes = np.array([complexity(block(tree_of(k))) for k in order[:REFINED]])
        order[:REFINED] = np.argsort(pool.raw[:REFINED] + cost * sizes, kind="stable")
    for k in order:
        tree = tree_of(k)
        key = space.behaviour(tree)
        if key in seen:
            continue
        seen.add(key)
        result = space.score(tree)
        out.append({"tree": tree, "J": result["J"], "rank": result["J"] - (NODE_COST - cost) * result["size"],
                    "sincere": result["sincere"], "both": result["both"], "answered": result["answered"],
                    "size": result["size"],
                    "screened": float(pool.J[k])})
        if len(out) >= 10 * count:
            break
    out.sort(key=lambda entry: entry["rank"])
    return out[:count]


def run(out: Path, runs: Path = Path("runs"), max_size: int = 8, same_size: float | None = None, combine: int = 1000,
        deeper: int = 300, deeper_conditions: int = 5000, top_train: int = 200, top_test: int = 20,
        workers: int = 4, estimate: bool = False, pixel_median: str = PIXEL_MEDIAN, maps: Path | None = None,
        vocabulary: str | None = None):
    """The search, written to `out`: the maps of the library (maps/), the best of the
    training (train.json), of the validation (validation.json), the test report and a
    summary (summary.md). With `estimate`, only the numbers of conditions and Conditionals
    and how long they take. `pixel_median` as evaluate.Scorer; `maps` the directory of the
    maps (out/maps), which every pixel median shares; `vocabulary`: "plain", "anchored" or "coarse",
    the library is that vocabulary (grammar.restrict_to_plain, restrict_to_coarse or restrict_to_anchored, by
    the caller), the coarse one with the conditions has_winner (holds)."""
    out.mkdir(parents=True, exist_ok=True)
    maps = out / "maps" if maps is None else maps
    train = _train(out, runs, max_size, same_size, combine, deeper, deeper_conditions, top_train, workers, estimate,
                   pixel_median, maps, vocabulary)
    if train is not None:
        validated = validate(out, train, workers, console.print, maps, pixel_median)
        report(out, validated, top_test, workers, console.print, maps, pixel_median)


def _train(out: Path, runs: Path, max_size: int, same_size: float | None, combine: int, deeper: int,
           deeper_conditions: int, top_train: int, workers: int, estimate: bool, pixel_median: str, maps: Path,
           vocabulary: str | None) -> dict[str, list[dict]] | None:
    """The training of run(): the best of each ranking, None with `estimate`. On its own, so that its maps,
    gigabytes, are out of memory before the workers of the validation and the test need it."""
    log = console.print
    started = time.perf_counter()
    store = MapStore.of(maps, TRAIN_SET, TRAIN_SIZE)
    sources = library(runs, max_size, vocabulary)
    probes = coarse_probes(sources) if vocabulary == "coarse" else []
    store.compute(sources + probes + duels(store), workers, log=log)
    items, alias = distinct(store, sources)
    probes = [probe for probe in probes if all(rows.get(probe, -1) >= 0 for rows in store.rows)]
    store.keep(items + probes + duels(store))
    space = Space(store, items, pixel_median=pixel_median, probes=probes, alias=alias)
    search = Search(space)
    log(f"library: {len(sources)} methods, {len(items)} of them distinct on {len(store.configs)} configurations "
        f"of {TRAIN_SET} (grid {TRAIN_SIZE}); {len(search.columns)} of {search.active.size} points differ")
    (out / "library.json").write_text(json.dumps({"sources": len(sources), "distinct": items, "alias": alias,
                                                  "J": dict(zip(items, search.J.round(6).tolist()))}, indent=1))
    pairs = len(items) * (len(items) - 1)
    first = simple(search).unique()
    same = SamePairs(search, same_size)
    timing = same.subset(np.arange(min(len(same), 2 * BATCH)))
    tick = time.perf_counter()
    search.run(timing)
    per_condition = (time.perf_counter() - tick) / max(len(timing), 1)
    log(f"conditions: {len(first)} elects, above and holds, {len(same)} same"
        f"{'' if same_size is None else f' (of a complexity of at most {same_size})'}, "
        f"{combine * (combine - 1) * 2} and; {pairs:,} pairs A != B; {per_condition * 1e3:.2f} ms a condition "
        f"({per_condition / pairs * 1e9:.3f} ns a Conditional, against ~0.35 s a method evaluated)")
    estimates = {"same": len(same) * per_condition, "simple": len(first) * per_condition,
                 "combined": combine * (combine - 1) * 2 * per_condition}
    log(f"estimated: {sum(estimates.values()) / 60:.0f} min for "
        f"{(len(first) + len(same) + combine * (combine - 1) * 2) * pairs:,.0f} Conditionals before the level deeper")
    if estimate:
        return None
    finals = Finals(space).best(top_train, log) if grammar.comparisons() else []
    store.compute(finals, workers, log=log)
    tick = time.perf_counter()
    same = same.unique()
    log(f"  {len(same)} distinct same conditions ({time.perf_counter() - tick:.0f} s)")
    stages, record = {}, {"library": len(sources), "distinct": len(items), "points": int(search.active.size),
                          "active": len(search.columns), "ms_per_condition": per_condition * 1e3}
    for label, conditions in (("simple", first), ("same", same)):
        tick = time.perf_counter()
        pools, best = search.run(conditions, log=log, label=label)
        stages[label] = (conditions, pools, best)
        record[label] = _stage(conditions, best, pairs, time.perf_counter() - tick)
    # the best above and same conditions, combined
    best_conditions = _best_conditions(stages, combine, but="elects")
    tick = time.perf_counter()
    both = combined(search, best_conditions).unique()
    pools, best = search.run(both, log=log, label="and")
    stages["and"] = (both, pools, best)
    record["and"] = _stage(both, best, pairs, time.perf_counter() - tick)
    # one level deeper: the best Conditionals and finals as items, with the best conditions
    found_first = {name: [] for name in COSTS}
    for name, cost in COSTS.items():
        for label, (conditions, pools, _) in stages.items():
            found_first[name] += candidates(space, conditions, pools[name], deeper, cost)
        found_first[name] = _best_distinct(space, found_first[name], deeper)
    deeper_items = [entry["tree"] for name in COSTS for entry in found_first[name]]
    deep_space = space.extended(deeper_items + finals)
    deep_search = Search(deep_space)
    deep_trees = _best_conditions(stages, deeper_conditions)
    deep_conditions = Conditions(deep_search, deep_trees)
    tick = time.perf_counter()
    deep_pools, best = deep_search.run(deep_conditions, log=log, label="deeper")
    count = len(deep_space.items)
    record["deeper"] = _stage(deep_conditions, best, count * (count - 1), time.perf_counter() - tick)
    nested = Nested(nested_conditions(search, stages, alias))
    log(f"nested: {len(nested.conditions)} conditions, {len(nested):,} pairs of them")
    tick = time.perf_counter()
    nested_pools = nested.run(log=log)
    record["nested"] = {"conditions": len(nested.conditions), "pairs": len(nested),
                        "conditionals": len(nested) * len(items) ** 3, "seconds": round(time.perf_counter() - tick, 1)}
    chained = []
    if grammar.CHAINS:
        tick = time.perf_counter()
        chains = Chains(search, stages)
        pool = chains.run(log=log)
        chained = candidates(space, chains, pool, top_train, NODE_COST)
        record["chains"] = {"families": len(chains.families), "steps": sum(len(steps) for steps, _ in chains.families),
                            "seconds": round(time.perf_counter() - tick, 1)}
    (out / "search.json").write_text(json.dumps(record, indent=1))
    train = {}
    for name, cost in COSTS.items():
        entries = found_first[name] + candidates(deep_space, deep_conditions, deep_pools[name], top_train, cost)
        train[name] = _best_distinct(deep_space, entries, top_train)
    for name, methods in (("alone", [items[k] for k in np.argsort(search.J)[:top_train]]), ("finals", finals)):
        train[name] = [{"tree": method} | {key: value for key, value in space.score(method).items() if key != "errors"}
                       for method in methods]
        for entry in train[name]:
            entry["rank"] = entry["J"]
    for name in ("nested", "nested_raw"):
        train[name] = candidates(space, nested, nested_pools["raw" if name == "nested_raw" else "J"], top_train,
                                 RANKINGS[name])
    train["chains"] = chained
    (out / "train.json").write_text(json.dumps({name: [_entry(e) for e in entries] for name, entries in train.items()},
                                               indent=1))
    log(f"search done in {(time.perf_counter() - started) / 60:.1f} min; best on {TRAIN_SET}: "
        + ", ".join(f"{name} {train[name][0]['rank']:.5f}" for name in RANKINGS if train[name]))
    return train


def _stage(conditions: Conditions, best: np.ndarray, pairs: int, seconds: float) -> dict:
    return {"conditions": len(conditions), "conditionals": len(conditions) * pairs, "seconds": round(seconds, 1),
            "best_J": float(best.min()) if len(best) else None}


def _best_conditions(stages: dict, count: int, but: str | None = None) -> list:
    """The `count` conditions of the stages of the least best J, none of the kind `but`."""
    labels = list(stages)
    best = np.concatenate([stages[label][2] for label in labels])
    owner = np.concatenate([np.full(len(stages[label][2]), k) for k, label in enumerate(labels)])
    within = np.concatenate([np.arange(len(stages[label][2])) for label in labels])
    out = []
    for k in np.argsort(best, kind="stable"):
        tree = stages[labels[owner[k]]][0][int(within[k])]
        if tree[0] != but:
            out.append(tree)
            if len(out) == count:
                break
    return out


def _best_distinct(space: Space, entries: list[dict], count: int) -> list[dict]:
    out, seen = [], set()
    for entry in sorted(entries, key=lambda e: e["rank"]):
        key = space.behaviour(entry["tree"])
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out[:count]


def _entry(entry: dict) -> dict:
    return {key: _json(value) for key, value in entry.items()} | {"method": repr(block(entry["tree"]))}


def validate(out: Path, train: dict[str, list[dict]], workers: int, log, maps: Path,
             pixel_median: str) -> dict[str, list[dict]]:
    """The best of the training scored on the validation set, from the maps of their
    primitives there, and the baselines (BASELINES) too."""
    from yeelab.build.methods import METHODS

    store = MapStore.of(maps, VALIDATION_SET, VALIDATION_SIZE)
    baselines = {name: repr(METHODS[name]) for name in BASELINES}
    needed = list(dict.fromkeys([leaf for entries in train.values() for entry in entries
                                 for leaf in leaves(entry["tree"])] + list(baselines.values())))
    store.compute(needed, workers, log=log)
    space = Space(store, needed, pixel_median=pixel_median)
    validated = {}
    for name, cost in RANKINGS.items():
        entries = []
        for entry in train[name]:
            result = space.score(entry["tree"])
            entries.append(entry | {"validation": result["J"],
                                    "validation_rank": result["J"] - (NODE_COST - cost) * result["size"],
                                    "validation_sincere": result["sincere"], "validation_both": result["both"],
                                    "validation_answered": result["answered"]})
        entries.sort(key=lambda entry: entry["validation_rank"])
        validated[name] = entries
    validated["baselines"] = [{"name": name, "method": source} | space.score(source)
                              for name, source in baselines.items()]
    (out / "validation.json").write_text(json.dumps(
        {name: [_entry(e) if "tree" in e else e for e in entries] for name, entries in validated.items()}, indent=1))
    return validated


TEST_SET, TEST_SIZE = "test", 32


def report(out: Path, validated: dict, top: int, workers: int, log, maps: Path, pixel_median: str):
    """The best of the validation of each ranking and the baselines on the test set, from
    the maps of their primitives there (test.json), and a summary against Star Two Round.
    The maps are the blocks run on the voters (as yeesearch.report does) and serve every
    pixel median."""
    from yeelab.build.methods import METHODS

    chosen = _chosen(validated, top)
    trees = {repr(block(as_tree(entry["tree"]))): as_tree(entry["tree"])
             for name in RANKINGS for entry in validated[name][:top]}
    baselines = {repr(METHODS[name]): name for name in BASELINES}
    trees |= {source: source for source in baselines}
    store = MapStore.of(maps, TEST_SET, TEST_SIZE)
    needed = list(dict.fromkeys(leaf for tree in trees.values() for leaf in leaves(tree)))
    store.compute(needed, workers, log=log)
    space = Space(store, needed, pixel_median=pixel_median)
    scores = {source: space.score(tree) for source, tree in trees.items()}
    (out / "test.json").write_text(json.dumps({"pixel_median": pixel_median, "chosen": chosen, "scores": scores},
                                              indent=1))
    summary(out, scores, chosen, validated, pixel_median)


def _chosen(validated: dict, top: int) -> dict[str, str]:
    """{source: label} of the best of the validation of each ranking."""
    chosen = {}
    for name in RANKINGS:
        for k, entry in enumerate(validated[name][:top]):
            chosen.setdefault(repr(block(as_tree(entry["tree"]))), f"{name} {k + 1}")
    return chosen


def summary_again(out: Path, top: int):
    """summary() from the files of a finished search."""
    validated = json.loads((out / "validation.json").read_text())
    for name in RANKINGS:
        for entry in validated.setdefault(name, []):  # of an older search, without chains or finals
            entry["tree"] = as_tree(entry["tree"])
    test = json.loads((out / "test.json").read_text())
    summary(out, test["scores"], test["chosen"], validated, test["pixel_median"])


def summary(out: Path, scores: dict[str, dict], chosen: dict[str, str], validated: dict, pixel_median: str):
    """summary.md: J and its parts on the test set, and on how many test configurations the
    error (evaluate.weighed, what J is the mean of) is lower and higher than Star Two Round's."""
    from yeelab.build.methods import METHODS

    base = weighed(scores[repr(METHODS["star_two_round"])]["errors"])
    named = {repr(METHODS[name]): name for name in BASELINES}
    powers = f", voters' powers of width {configs.POWER_WIDTH:g}" if configs.POWER_WIDTH else ""
    burial = f"burial {BURYING[0]:.0%} ± {BURYING[1]:.0%}{powers}"
    lines = [f"test set, grid {TEST_SIZE}, pixel median {pixel_median}, {burial}", "",
             "| method | J test | J − size | sincere | both | answered | better than STR | worse | size "
             "| J validation |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    table = Table(title=f"test set, grid {TEST_SIZE}, pixel median {pixel_median} ({burial}); "
                        "against Star Two Round (STR)")
    for column in ("", "J", "J − size", "sincere", "both", "answered", "better", "worse", "size", "J valid."):
        table.add_column(column, justify="left" if not column else "right")
    validation = {repr(block(e["tree"])): e["validation"] for name in RANKINGS for e in validated[name]}
    validation |= {e["method"]: e["J"] for e in validated["baselines"]}
    for source, score in sorted(scores.items(), key=lambda item: item[1]["J"]):
        mine = weighed(score["errors"])
        better, worse = np.mean(mine < base - 1e-9), np.mean(mine > base + 1e-9)
        label = " = ".join(name for name in (named.get(source), chosen.get(source)) if name)
        cells = [label, f"{score['J']:.4f}", f"{score['J'] - NODE_COST * score['size']:.4f}",
                 *(f"{score[key]:.4f}" for key in ("sincere", "both", "answered")), f"{better:.0%}", f"{worse:.0%}",
                 f"{score['size']:.1f}", f"{validation.get(source, float('nan')):.4f}"]
        table.add_row(*cells)
        lines.append("| " + " | ".join(cells) + " |")
    console.print(table)
    lines.append("")
    for source, score in sorted(scores.items(), key=lambda item: item[1]["J"]):
        if source in chosen:
            lines.append(f"- **{chosen[source]}**: `{source}`")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
