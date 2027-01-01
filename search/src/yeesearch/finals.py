"""Every final of two methods of a library (the items of a conditional.Space):
Unbeaten(comparison, among=A | B), whichever of the winners of A and B beats the other in the
comparison, and the winner of both where they agree or one elects no one. Such a method is
longer than those the library enumerates: search_7 and its variants are finals.

Who beats whom does not depend on A and B, so the maps of the library and of the duel of every
two candidates (duels) give what a final elects at every point in each of evaluate.STATES
without running a block, and J but for its cost of the size exactly: the answered tactics and
the trimmed mean too."""

import itertools
import time

import numpy as np
from numba import njit

from yeelab.build import Unbeaten
from yeelab.margin.metrics import extended
from yeelab.threads import in_chunks

from yeesearch import grammar
from yeesearch.complexity import complexity
from yeesearch.evaluate import NODE_COST, SCENARIOS, SHARES, TRIM, WEIGHTS
from yeesearch.pool import parse
from yeesearch.primitives import Both, MapStore

REFINED = 2000  # best finals of each comparison, by the size of their two methods together, whose own size is taken
CHUNK = 500  # finals a thread scores at a time


def duels(store: MapStore) -> list[str]:
    """The sources of the duels, by the comparison and then the two candidates, whose maps Finals reads."""
    candidates = range(max(config.n_candidates for config in store.configs))
    return [repr(Unbeaten(comparison, among=Both(*pair))) for comparison in grammar.comparisons()
            for pair in itertools.combinations(candidates, 2)]


@njit(cache=True, nogil=True, error_model="numpy")
def _errors(pairs, maps, won, lost, chance, core, frontrunners, starts, weights, shares, cut, out):
    """J without the cost of the size of the finals of `pairs` (N, 2) of the methods of `maps`
    (P, points, 11), the candidates counted from 1, 0 no one: `won` (points, 11, W, W) who beats
    whom, `lost` (points, W) what each winner loses, `chance` a random one, `core` the points that
    always count (evaluate.Scorer); those of a configuration and of one of the `shares`, by their
    weights, start at `starts`; `cut` configurations are left out at each end of the mean."""
    errors = np.empty((len(starts) - 1) // len(shares))
    # what the winner of each scenario loses at each point, but of "unanswered", which has no weight
    mine = np.empty((4, np.diff(starts).max()))
    for n in range(len(pairs)):
        first, second = maps[pairs[n, 0]], maps[pairs[n, 1]]
        for k in range(len(errors)):
            total = 0.0
            for b in range(len(shares)):
                start, stop = starts[k * len(shares) + b], starts[k * len(shares) + b + 1]
                for p in range(start, stop):
                    sincere = won[p, 0, first[p, 0], second[p, 0]]
                    both_score = won[p, 2, first[p, 2], second[p, 2]]
                    answered = sincere
                    for camp in range(2):  # as evaluate.elected
                        one, other = frontrunners[p, camp], frontrunners[p, 1 - camp]
                        if sincere != other:
                            continue
                        for alone, answer in ((3 + camp, 5 + camp), (7 + camp, 9 + camp)):  # burying, a pushover
                            if (won[p, alone, first[p, alone], second[p, alone]] == one
                                    and won[p, answer, first[p, answer], second[p, answer]] != other
                                    and (alone > 4 or both_score != other)):
                                answered = one
                    mine[0, p - start] = lost[p, sincere]
                    mine[1, p - start] = lost[p, won[p, 1, first[p, 1], second[p, 1]]]
                    mine[2, p - start] = lost[p, both_score]
                    mine[3, p - start] = lost[p, answered]
                for s in range(4):
                    if weights[s] > 0:
                        loss, random = extended(mine[s, :stop - start], chance[start:stop], core[start:stop])
                        total += weights[s] * shares[b] * loss / random
            errors[k] = total
        errors.sort()
        out[n] = errors[cut:len(errors) - cut].mean()


class Finals:
    """The finals of the items of a Space, whose store has the maps of the duels, in every
    comparison of the grammar (grammar.comparisons)."""

    def __init__(self, space):
        self.space, self.comparisons = space, grammar.comparisons()
        inside = space.chance > 0  # the points that weigh anything
        self.maps = np.ascontiguousarray(space.maps[:, :, inside].transpose(0, 2, 1) + 1)
        winners = np.array([space.map_of(duel) for duel in duels(space.store)])[:, :, inside] + 1
        winners = winners.reshape(len(self.comparisons), -1, *winners.shape[1:]).transpose(0, 3, 2, 1)
        each = np.arange(space.cycle + 1)
        a, b = np.array(list(itertools.combinations(each[1:], 2))).T
        self.won = np.zeros((*winners.shape[:3], len(each), len(each)), np.int8)  # of every comparison
        self.won[..., a, b] = self.won[..., b, a] = winners
        self.won[..., each, each] = self.won[..., each, 0] = self.won[..., 0, each] = each
        self.lost = np.roll(space.lost[inside], 1, axis=1)  # the last column is that of no winner
        self.chance, self.core = space.chance[inside], space.core[inside]
        self.frontrunners = space.frontrunners[inside] + 1
        self.starts = np.append(0, np.cumsum(inside.reshape(len(inside), len(SHARES), -1).sum(axis=-1)))

    def errors(self, comparison: int, pairs: np.ndarray) -> np.ndarray:
        """J without the cost of the size of the finals of pairs (N, 2) of items in a comparison, by its index."""
        out, cut = np.empty(len(pairs)), int(TRIM * len(self.space.configs))
        weights, shares = np.array([WEIGHTS[name] for name in SCENARIOS]), np.array([weight for _, weight in SHARES])
        in_chunks(lambda start, stop: _errors(pairs[start:stop], self.maps, self.won[comparison], self.lost,
                                              self.chance, self.core, self.frontrunners, self.starts, weights,
                                              shares, cut, out[start:stop]),
                  len(pairs), CHUNK)
        return out

    def best(self, count: int, log=print) -> list[str]:
        """The sources of the `count` finals of the least J, of those of the same errors the smallest, of
        every two items that the grammar takes as finalists."""
        slot, start = grammar.RULES["union"].children[0], time.perf_counter()
        blocks = [parse(item) for item in self.space.items]
        finalists = [k for k, block in enumerate(blocks) if grammar.from_block(block, slot) is not None]
        pairs = np.array(list(itertools.combinations(finalists, 2)))
        a, b = pairs.T
        cost = NODE_COST * (self.space.sizes[a] + self.space.sizes[b] - self.space.shared[a, b])
        found = []
        for n, comparison in enumerate(self.comparisons):
            errors = self.errors(n, pairs)
            for k in np.argsort(errors + cost)[:REFINED]:
                final = Unbeaten(comparison, among=blocks[a[k]] | blocks[b[k]])
                found.append((errors[k] + NODE_COST * complexity(final), errors[k], repr(final)))
            log(f"  finals: {n + 1}/{len(self.comparisons)} comparisons of the winners of {len(pairs):,} pairs of "
                f"methods, {time.perf_counter() - start:.0f} s, best J {min(found)[0]:.5f}")
        alike = {}
        for _, error, source in sorted(found):
            alike.setdefault(error, source)
        return list(alike.values())[:count]
