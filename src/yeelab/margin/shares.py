"""Voter shares that a voting method needs, fast enough to follow a dragged candidate.

Computing the complete ranking profile needs all cells of the bisector arrangement:
O(C^4) edges for C candidates (468 slanted edges for 8). Most methods need far less:

    borda, baldwin, nanson, schulze,  pairwise shares d[c, e] = P(c ranked above e),
    condorcet, minimax, black         one half-plane per pair (C (C - 1) / 2 edges)
    fptp                              first-choice shares, the C Voronoi cells
    koth                              both of these: the king by first choices, its
                                      challengers by pairwise shares
    irv                               the whole profile (first choices among every
                                      remaining set)
    dac                               the whole profile (the first k candidates of
                                      every ranking, for every k)
    score                             the part of the top score a candidate does not
                                      get, and score comparisons: these voters have
                                      curved borders, so the shares come from a grid of
                                      voters, not polygons
    mj                                the share of the voters who give a candidate each
                                      score, from the same grid

(Borda needs only pairwise shares: a ballot gives c one point per candidate ranked
below c, so c's expected score is sum_e d[c, e].)

Every share of a polygon is a sum over its edges: Green's theorem edge integrals
(compiled on the tabulated CDFs of beta_tables.py) for Beta voters, signed triangles
with Owen's T (normal.triangle_terms) for normal voters. An edge
term depends only on the edge, so they are cached by their endpoints: dragging one
candidate moves only its C - 1 bisectors, and only edges on those are new.
For normal voters a half-plane holds Phi(signed distance / sigma) of the voters, so
their pairwise shares need no edges at all.

All of these are at the interpolation nodes, shape (N, N, ...); regions.py
interpolates them to the points where the methods are evaluated. The score shares are
computed at those points themselves (unscored_shares, graded_shares).
"""

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import betainc, betaincc, logit, ndtr

from yeelab import normal, ranking_cells, score, threads
from yeelab.distributions import Distribution
from yeelab.margin.beta_tables import TabulatedBeta
from yeelab.ranking_cells import NODES, QUAD_NODES, Spread, _clip

PIXELS = 300  # the outermost medians are 1/2 and 1 - 1/2 pixel from the walls
CACHE_BYTES = 64 * 2**20  # edge integrals kept between requests
SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
CENTRE = np.array([0.5, 0.5])  # of the strips of a tilt (build.voters.Striped)
# The voter grid of the score shares (_grid_lines): cells per axis across the unit
# square, ballots per axis in a cell that a border crosses, the smallest cell at a wall
# (Beta voters) and the growth of the cells beyond the square (normal voters).
GRID_CELLS = 256
GRID_SUB = 8
WALL_CELL = 1e-6
OUTSIDE_GROWTH = 1.1


def node_count(distribution: Distribution, deviation: float) -> int:
    """Interpolation nodes per axis. Narrow Beta voters (deviation below 0.1) change
    the shares faster than NODES follow: at 0.05 they would sum to up to 1.025."""
    return 2 * NODES - 1 if distribution == "beta" and deviation < 0.1 else NODES


@dataclass(frozen=True)
class Model:
    """Voters of every pixel: distribution, deviation, and the Beta spread rule
    (None for normal voters). Hashable, so it keys the caches."""

    distribution: Distribution
    deviation: float
    spread: Spread | None = None
    pixels: int = PIXELS
    power_width: float = 0.0  # of the voters' own powers of their score ballots (score.lognormal_powers)

    @cached_property
    def nodes(self) -> int:
        return node_count(self.distribution, self.deviation)

    @cached_property
    def medians(self) -> np.ndarray:
        """Node medians (Beta) or means (normal), per axis."""
        if self.distribution == "beta":
            return ranking_cells.node_params(self.pixels, self.nodes, self.deviation, self.spread)[0]
        return normal.node_medians(self.pixels, self.nodes)

    def transform(self, medians):
        """The variable the nodes are Chebyshev points in (see node_medians)."""
        return logit(medians) if self.distribution == "beta" else medians

    @property
    def split(self) -> float | None:
        """Where the two grids of Beta nodes meet in transform(median), logit(1/2) = 0;
        None for normal voters, whose nodes are one grid."""
        return 0.0 if self.distribution == "beta" else None

    @property
    def sigma(self) -> float:
        return normal.sigma_from_deviation(self.deviation)


@lru_cache(maxsize=4)  # ~11 MB each at 49 nodes, built in ~0.2 s
def _beta_tables(model: Model) -> TabulatedBeta:
    params = ranking_cells.node_params(model.pixels, model.nodes, model.deviation, model.spread)[1]
    return TabulatedBeta(params)


_tables_lock = threading.Lock()


def beta_tables(model: Model) -> TabulatedBeta:
    """CDF tables of the model's nodes, built once: the lock keeps the threads that
    ask for them first from each building their own."""
    with _tables_lock:
        return _beta_tables(model)

# ---------------------------------------------------------------- Edge cache


class _EdgeCache:
    """Edge terms (N, N) by (model, start, end), least recently used dropped
    first once they take more than CACHE_BYTES. `misses` counts computed edges."""

    def __init__(self, max_bytes):
        self.max_bytes, self.bytes, self.misses = max_bytes, 0, 0
        self._items = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                self._items.move_to_end(key)
            return value

    def put(self, key, value):
        with self._lock:
            if key in self._items:
                return
            self._items[key] = value
            self.bytes += value.nbytes
            self.misses += 1
            while self.bytes > self.max_bytes and len(self._items) > 1:
                self.bytes -= self._items.popitem(last=False)[1].nbytes

    def clear(self):
        with self._lock:
            self._items.clear()
            self.bytes = self.misses = 0


edge_cache = _EdgeCache(CACHE_BYTES)
_QUADRATURE = np.polynomial.legendre.leggauss(QUAD_NODES)


def _point_key(p):
    return round(float(p[0]), 9), round(float(p[1]), 9)


def _edge_key(start, end):
    """(canonical key, sign, canonical start, canonical end): each edge is stored
    once, with its lexicographically smaller endpoint first."""
    ks, ke = _point_key(start), _point_key(end)
    if ks <= ke:
        return (ks, ke), 1.0, start, end
    return (ke, ks), -1.0, end, start


def _edge_terms(model, segments):
    """Edge terms of the segments [(start, end), ...], each (N, N)."""
    if model.distribution == "beta":
        return beta_tables(model).edge_terms(np.reshape(segments, (-1, 4)), *_QUADRATURE)
    return normal.triangle_terms(np.reshape(segments, (-1, 4)), model.medians, model.sigma)


def edge_integrals(model: Model, edges):
    """(sign, term) of the segments `edges` [(start, end), ...]: the term (N, N) of the
    canonical edge from the cache, the missing ones computed and cached; the
    segment's term is sign * term."""
    keyed = [_edge_key(np.asarray(s, dtype=np.float64), np.asarray(e, dtype=np.float64))
             for s, e in edges]
    unique = {key: (start, end) for key, _, start, end in keyed}
    values = {key: edge_cache.get((model, key)) for key in unique}
    missing = [key for key, value in values.items() if value is None]
    if missing:
        for key, value in zip(missing, _edge_terms(model, [unique[key] for key in missing])):
            edge_cache.put((model, key), value)
            values[key] = value
    return [(sign, values[key]) for key, sign, _, _ in keyed]


def _polygon_shares(model: Model, polygons):
    """Voter share of each convex CCW polygon (None = empty), shape (N, N, P)."""
    edges, owner = [], []
    for p, poly in enumerate(polygons):
        if poly is None:
            continue
        for k in range(len(poly)):
            edges.append((poly[k], poly[(k + 1) % len(poly)]))
            owner.append(p)
    shares = np.zeros((len(polygons), model.nodes, model.nodes))  # contiguous per polygon
    for p, (sign, term) in zip(owner, edge_integrals(model, edges)):
        if sign > 0:
            shares[p] += term
        else:
            shares[p] -= term
    return np.clip(np.moveaxis(shares, 0, -1), 0.0, 1.0)

# ---------------------------------------------------------------- Shares


def _half_plane(candidates, c, e, box=SQUARE):
    """Part of `box` closer to candidate c than to e (convex CCW, or None)."""
    normal_ = 2 * (candidates[e] - candidates[c])
    offset = candidates[e] @ candidates[e] - candidates[c] @ candidates[c]
    return _clip(box, normal_, offset)


def pairwise_shares(candidates, model: Model) -> np.ndarray:
    """d[i, j, c, e] = share of the voters of node (i, j) ranking c above e;
    d[..., c, c] = 0. Shape (N, N, C, C)."""
    candidates = np.asarray(candidates, dtype=np.float64)
    n = len(candidates)
    pairs = [(c, e) for c in range(n) for e in range(c + 1, n)]
    if model.distribution == "beta":
        above = _polygon_shares(model, [_half_plane(candidates, c, e) for c, e in pairs])
    else:
        # c above e  <=>  (e - c) . p < (|e|^2 - |c|^2) / 2, and (e - c) . p is normal
        m = model.medians
        above = np.empty((len(m), len(m), len(pairs)))
        for k, (c, e) in enumerate(pairs):
            diff = candidates[e] - candidates[c]
            threshold = (candidates[e] @ candidates[e] - candidates[c] @ candidates[c]) / 2
            mean = diff[0] * m[:, None] + diff[1] * m[None, :]
            above[..., k] = ndtr((threshold - mean) / (model.sigma * np.linalg.norm(diff)))
    d = np.zeros((*above.shape[:2], n, n))
    for k, (c, e) in enumerate(pairs):
        d[..., c, e], d[..., e, c] = above[..., k], 1 - above[..., k]
    return d


def _voter_box(model: Model) -> np.ndarray:
    """Where the voters are: the unit square, or for normal voters, who can leave it,
    the box of normal.normal_cells."""
    if model.distribution == "beta":
        return SQUARE
    margin = normal.BOX * model.sigma
    return np.array([[-margin, -margin], [1 + margin, -margin],
                     [1 + margin, 1 + margin], [-margin, 1 + margin]])


def voronoi_cells(candidates, box=SQUARE):
    """Voronoi cell of each candidate within `box` (convex CCW, or None)."""
    candidates = np.asarray(candidates, dtype=np.float64)
    cells = []
    for c in range(len(candidates)):
        cell = box
        for e in range(len(candidates)):
            if e != c and cell is not None:
                cell = _half_plane(candidates, c, e, cell)
        cells.append(cell)
    return cells


def first_choice_shares(candidates, model: Model) -> np.ndarray:
    """first[i, j, c] = share of the voters of node (i, j) whose first choice is c,
    shape (N, N, C)."""
    return _polygon_shares(model, voronoi_cells(candidates, _voter_box(model)))


def ranking_shares(candidates, model: Model):
    """Return rankings (R, C) and shares (N, N, R) at interpolation nodes, using
    the cells of the bisector arrangement and cached edge integrals."""
    rankings, polygons = _ranking_polygons(candidates, model)
    return rankings, _polygon_shares(model, polygons)


def _ranking_polygons(candidates, model: Model):
    candidates = np.asarray(candidates, dtype=np.float64)
    if model.distribution == "beta":
        polygons, rankings = ranking_cells.ranking_cells(candidates)
    else:
        polygons, rankings = normal.normal_cells(candidates, model.sigma)
    return rankings, polygons

# ---------------------------------------------------------------- Strips


def _strip_cut(polygon, direction, low, high):
    """The part of convex CCW `polygon` (or None) with low <= direction . (p - CENTRE)
    <= high, or None; an infinite bound cuts nothing."""
    shift = direction @ CENTRE
    if polygon is not None and np.isfinite(high):
        polygon = _clip(polygon, direction, high + shift)
    if polygon is not None and np.isfinite(low):
        polygon = _clip(polygon, -direction, -(low + shift))
    return polygon


def _strip_bounds(bounds) -> list[tuple[float, float]]:
    """(low, high) of every strip of the borders `bounds` (K + 1,): the first and the
    last reach on beyond the square, where normal voters are too."""
    bounds = np.array(bounds, dtype=np.float64)
    bounds[0], bounds[-1] = -np.inf, np.inf
    return list(zip(bounds[:-1], bounds[1:]))


def _strip_shares(model: Model, polygons, direction, bounds, total=None) -> list[np.ndarray]:
    """_polygon_shares of the part of every polygon in each strip of `direction` and
    `bounds`, (N, N, P) per strip, from one pass over the edges. With the shares of the
    whole polygons `total` (N, N, P), the parts are scaled to add up to them exactly.

    Why scaled: an edge cut by the strips is integrated in pieces, and the pieces of the
    narrowest voters at a corner add up to the whole only to about 2e-4 (the quadrature
    of beta_tables.py). The strategies of a tilt move the shares of each strip, and the
    voters would change by that much where the tilt is all but 0."""
    direction = np.asarray(direction, dtype=np.float64)
    strips = _strip_bounds(bounds)
    parts = [_strip_cut(polygon, direction, low, high) for low, high in strips for polygon in polygons]
    parts = np.split(_polygon_shares(model, parts), len(strips), axis=-1)
    if total is None:
        return parts
    whole = sum(parts)
    scale = np.divide(total, whole, out=np.ones_like(whole), where=whole > 0)
    return [part * scale for part in parts]


def strip_mass(model: Model, direction, bounds) -> np.ndarray:
    """The share of the voters of every node in each strip across `direction` between
    the borders `bounds` (K + 1,) of t = direction . (p - CENTRE), (K, N, N)."""
    return np.stack([shares[..., 0] for shares in _strip_shares(model, [_voter_box(model)], direction, bounds)])


def strip_first_choice_shares(candidates, model: Model, direction, bounds) -> list[np.ndarray]:
    """first_choice_shares of the voters of each strip (strip_mass), (N, N, C) each,
    adding up to them."""
    cells = voronoi_cells(candidates, _voter_box(model))
    return _strip_shares(model, cells, direction, bounds, _polygon_shares(model, cells))


def strip_pairwise_shares(candidates, model: Model, direction, bounds) -> list[np.ndarray]:
    """pairwise_shares of the voters of each strip (strip_mass), (N, N, C, C) each: of
    both half-planes of every pair, normal voters too, so d[c, e] + d[e, c] is the
    strip's share of the voters; adding up to pairwise_shares."""
    candidates = np.asarray(candidates, dtype=np.float64)
    n, box = len(candidates), _voter_box(model)
    pairs = [(c, e) for c in range(n) for e in range(n) if c != e]
    total = pairwise_shares(candidates, model)[..., [c for c, _ in pairs], [e for _, e in pairs]]
    out = []
    for above in _strip_shares(model, [_half_plane(candidates, c, e, box) for c, e in pairs], direction, bounds,
                               total):
        d = np.zeros((*above.shape[:2], n, n))
        for k, (c, e) in enumerate(pairs):
            d[..., c, e] = above[..., k]
        out.append(d)
    return out


def strip_ranking_shares(candidates, model: Model, direction, bounds):
    """ranking_shares of the voters of each strip (strip_mass), adding up to them:
    rankings (R, C), and for each strip the rows of those whose cells it cuts (R_k,) and
    their shares (N, N, R_k). A cell is small and cut by one or two strips, so the strips
    hold not much more than the profile; every ranking is in one at least."""
    rankings, polygons = _ranking_polygons(candidates, model)
    direction = np.asarray(direction, dtype=np.float64)
    inside = np.array([[_strip_cut(polygon, direction, low, high) is not None for polygon in polygons]
                       for low, high in _strip_bounds(bounds)])
    centres = np.array([polygon.mean(axis=0) for polygon in polygons]) - CENTRE
    inside[np.searchsorted(np.asarray(bounds)[1:-1], centres @ direction), np.arange(len(polygons))] = True
    shares = _strip_shares(model, polygons, direction, bounds, _polygon_shares(model, polygons))
    return rankings, [(np.flatnonzero(rows), part[..., rows]) for rows, part in zip(inside, shares)]


def strip_masks(model: Model, direction, bounds) -> np.ndarray:
    """(K, X, Y): 1 where the rectangle of the voter grid (_grid_lines) has its centre in
    the strip, else 0. The score shares of the voters of a strip are those of the voter
    grid with the rectangles of its voters (unscored_shares(masks=...), ScoreGrid.within):
    a rectangle that a border of the strips crosses counts whole in one of them."""
    lines = _grid_lines(model)
    centres = (lines[:-1] + lines[1:]) / 2
    direction = np.asarray(direction, dtype=np.float64)
    t = direction[0] * (centres[:, None] - CENTRE[0]) + direction[1] * (centres[None, :] - CENTRE[1])
    strip = np.searchsorted(np.asarray(bounds)[1:-1], t, side="right")
    return (strip[None] == np.arange(len(bounds) - 1)[:, None, None]).astype(np.float64)

# ---------------------------------------------------------------- Score


def _grid_lines(model: Model) -> np.ndarray:
    """Lines of the voter grid along one axis, increasing: GRID_CELLS equal cells
    across the unit square, and smaller or larger ones where the voters call for them.

    Beta voters: the cell at each wall is halved again and again down to WALL_CELL. The
    density of a Beta with a < 1 is infinite at the wall, and the voters of a pixel next
    to a wall sit within a small fraction of an equal cell.
    Normal voters: beyond the square the cells grow by OUTSIDE_GROWTH each, out to the
    box of normal.normal_cells, where the density is smooth and no candidate is near."""
    step = 1.0 / GRID_CELLS
    inside = np.linspace(0.0, 1.0, GRID_CELLS + 1)
    if model.distribution == "beta":
        halves = step / 2.0 ** np.arange(1, 1 + int(np.ceil(np.log2(step / WALL_CELL))))
        return np.concatenate([[0.0], halves[::-1], inside[1:-1], 1 - halves, [1.0]])
    outside, reach = [], normal.BOX * model.sigma
    while not outside or outside[-1] < reach:
        step *= OUTSIDE_GROWTH
        outside.append((outside[-1] if outside else 0.0) + step)
    outside = np.array(outside)
    return np.concatenate([-outside[::-1], inside, 1 + outside])


def _signed_cdf(model: Model, medians, lines, below) -> np.ndarray:
    """The CDF F of the voters with each median at the lines, shape (M, K + 1): F at
    the lines marked in `below`, those up to the median, and F - 1, minus the share
    beyond the line, at the others. Both are computed directly, so the differences of
    neighbours keep their precision in both tails (1 - 1e-20 is 1)."""
    if model.distribution == "normal":
        z = (lines - medians[:, None]) / model.sigma
        return np.where(below, ndtr(z), -ndtr(-z))
    params = ranking_cells.beta_params_at(medians, model.deviation, model.spread)

    def block(rows):
        a, b = params[rows, :1], params[rows, 1:]
        beyond = betaincc(a, b, lines, out=np.zeros(below[rows].shape), where=~below[rows])
        return betainc(a, b, lines, out=-beyond, where=below[rows])

    # scipy's betainc releases the GIL: blocks of medians in parallel
    blocks = np.array_split(np.arange(len(medians)), min(len(medians), os.cpu_count() or 1))
    return np.concatenate(list(threads.pool.map(block, blocks)))


@lru_cache(maxsize=32)  # < 1 MB each; Beta voters take ~0.1 s at the 322 points of the UI
def _cached_voter_grid(model: Model, medians: bytes):
    medians = np.frombuffer(medians)
    lines = _grid_lines(model)
    below = lines <= medians[:, None]
    mass = np.diff(_signed_cdf(model, medians, lines, below), axis=1)
    mass[below[:, :-1] & ~below[:, 1:]] += 1  # the cell with the median: from F to F - 1
    lines.setflags(write=False)
    mass.setflags(write=False)
    return lines, mass


def _voter_grid(model: Model, medians):
    """(lines (K + 1,), mass (M, K)) of the voter grid: its lines along one axis
    (_grid_lines) and the share of the voters with each of the `medians` (M,) between
    two neighbouring lines, from the exact CDF and exact in the tails too. Both axes
    have the same lines, so a rectangle of the grid holds mass[i, k] * mass[j, l] of the
    voters with median (medians[i], medians[j]). Kept by the medians; read-only."""
    return _cached_voter_grid(model, np.ascontiguousarray(medians, dtype=np.float64).tobytes())


BALLOT_TABLES = 8  # kept: a few MB each; all score shares of a ballot, and both grids of a drag, share one


def _ballot_table(candidates: bytes, model: Model, levels, rule, delta, mu, kappa, power, votes, by_order):
    lines = _grid_lines(model)
    return score.ballot_table(lines, lines, np.frombuffer(candidates).reshape(-1, 2), levels, GRID_SUB, rule, delta,
                              mu=mu, kappa=kappa, power=power, votes=votes, by_order=by_order,
                              power_width=model.power_width)


_cached_ballots = lru_cache(maxsize=BALLOT_TABLES)(_ballot_table)


def keep_ballots(tables: int = BALLOT_TABLES):
    """Keeps this many ballot tables from now on, and forgets those kept: more than
    BALLOT_TABLES where one set of candidates is read on more score ballots than that in
    turns (yee-search prepares a dozen for every configuration), so that each is built
    once."""
    global _cached_ballots
    _cached_ballots = lru_cache(maxsize=tables)(_ballot_table)


def ballots(candidates, model: Model, levels: int, rule: score.Rule = score.RANGE, delta: float = score.DELTA,
            mu: float = score.MU, kappa: float = score.KAPPA, power: float = score.POWER,
            votes: tuple[int, int, int] = score.VOTES, by_order: bool = False) -> score.BallotTable:
    """The ballots of the voter grid of the model (score.ballot_table), kept by the
    candidates and the ballot: they do not depend on the medians, so every score share of
    a ballot, at any points, comes from one pass over the grid."""
    candidates = np.ascontiguousarray(candidates, dtype=np.float64)
    return _cached_ballots(candidates.tobytes(), model, levels, rule, float(delta), float(mu), float(kappa),
                           float(power), tuple(votes), by_order)


def unscored_shares(candidates, model: Model, levels: int, medians,
                    rule: score.Rule = score.RANGE, delta: float = score.DELTA, *,
                    mu: float = score.MU, kappa: float = score.KAPPA,
                    power: float = score.POWER, votes: tuple[int, int, int] = score.VOTES,
                    by_order: bool = False, masks: np.ndarray | None = None) -> np.ndarray | list[np.ndarray]:
    """unscored[i, j, c] = mean part of the top score that the voters with median
    (medians[i], medians[j]) do not give c on a score ballot with `levels` scores by
    `rule`, `delta`, `mu`, `kappa`, `power` and `votes` (yeelab.score), from 0 to 1, shape (M, M, C). The mean score of c
    is the top score, levels - 1, times 1 minus this. With two levels it is the share of
    the voters who do not approve c.

    Why the part not given: far from the candidates, narrow voters all give the same
    candidates the top score, and the mean scores of those are the top score to
    rounding. Which of them leads is decided by the few voters who give each less,
    1e-20 of them or fewer. The parts not given are sums of small terms here, with no
    negative ones, so they are exact in relative terms.

    The voters who give a candidate a score have curved borders (yeelab.score), so
    their share is not a sum of edge terms like the others. The plane is cut into the
    rectangles of the voter grid instead: score.unscored gives the mean points below
    the top score in each rectangle, which are added up with the exact share of the
    voters it holds. Only the borders within a rectangle are approximate: the share who
    approve, with two levels, is within about 1e-3 of the exact one (tests/test_score.py).
    Normal voters beyond the grid, less than 1e-19 of them, count as giving the top
    score.

    The shares are not interpolated from the nodes: a tail of 1e-20 is far below the
    error of the interpolant, and one more median costs only a row of each product. The
    ballots of the grid are kept (ballots), so the other score shares of the same ballot
    cost only their sums; by_order takes them from the table of given() and raised(),
    whose rectangles also keep one order of distance, so that one pass serves all.

    With `masks` (K, X, Y), the shares of the voters of the rectangles of each mask
    (strip_masks), one array each."""
    mass = _voter_grid(model, medians)[1]
    table = ballots(candidates, model, levels, rule, delta, mu, kappa, power, votes, by_order)
    short = score.tabulate(table, score.UNSCORED).astype(np.float64)
    if masks is not None:
        return [np.moveaxis(mass @ (short * mask) @ mass.T, 0, -1) / (levels - 1) for mask in masks]
    return np.moveaxis(mass @ short @ mass.T, 0, -1) / (levels - 1)


def graded_shares(candidates, model: Model, levels: int, medians,
                  rule: score.Rule = score.RANGE, delta: float = score.DELTA, *,
                  mu: float = score.MU, kappa: float = score.KAPPA,
                  power: float = score.POWER, votes: tuple[int, int, int] = score.VOTES,
                  by_order: bool = False, masks: np.ndarray | None = None) -> np.ndarray | list[np.ndarray]:
    """graded[i, j, c, k] = share of the voters with median (medians[i], medians[j]) who
    give c the score k on a score ballot with `levels` scores by `rule`, `delta`, `mu`,
    `kappa`, `power` and `votes` (yeelab.score), shape (M, M, C, levels): what the median of the
    ballot reads (build.judgment). Each share is summed over the voter grid like
    unscored_shares, which is sum_k (levels - 1 - k) graded[..., k] / (levels - 1), from
    the same kept ballots: one pair of matrix products per score and candidate instead of
    one per candidate. Every share is a sum of terms of one sign, so it is exact in
    relative terms where it is tiny, as the part not given is. With `masks`, those of
    the voters of each mask, as in unscored_shares."""
    mass = _voter_grid(model, medians)[1]
    short = score.tabulate(ballots(candidates, model, levels, rule, delta, mu, kappa, power, votes, by_order),
                           score.GRADES)
    n, m = len(candidates), len(medians)
    out = []
    for mask in [None] if masks is None else masks:
        graded = np.empty((m, m, n, levels))
        for c in range(n):  # (levels, M, M) for each candidate: a few MB at a time
            part = short[c].astype(np.float64) if mask is None else short[c] * mask
            graded[:, :, c] = np.moveaxis(mass @ part @ mass.T, 0, -1)
        out.append(graded)
    return out[0] if masks is None else out


def score_comparison_shares(candidates, model: Model, medians, levels: int,
                            rule: score.Rule = score.RANGE, delta: float = score.DELTA, *,
                            mu: float = score.MU, kappa: float = score.KAPPA,
                            power: float = score.POWER, votes: tuple[int, int, int] = score.VOTES,
                            by_order: bool = False, tie_weight: float = 0.0,
                            masks: np.ndarray | None = None) -> np.ndarray | list[np.ndarray]:
    """Score-comparison differences at each median, weighting ordinal preferences where
    the pair has equal scores by `tie_weight`. From the kept ballots, like unscored_shares,
    and with `masks` those of the voters of each mask."""
    mass = _voter_grid(model, medians)[1]
    table = ballots(candidates, model, levels, rule, delta, mu, kappa, power, votes, by_order or tie_weight > 0)
    short = score.tabulate(table, score.COMPARISONS, tie_weight).astype(np.float64)
    n, m = len(candidates), len(medians)
    out = []
    for mask in [None] if masks is None else masks:
        comparisons = np.zeros((m, m, n, n), dtype=np.float64)
        for c in range(n):
            for e in range(c + 1, n):
                comparisons[:, :, c, e] = mass @ (short[c, e] if mask is None else short[c, e] * mask) @ mass.T
                comparisons[:, :, e, c] = -comparisons[:, :, c, e]
        out.append(comparisons)
    return out[0] if masks is None else out


def _pair_shares(kind, candidates, model: Model, medians, levels, rule, delta, mu, kappa, power, votes):
    """score.tabulate(kind) (GIVEN or RAISED) of the kept ballots by order, weighed with the
    voters of each median, as a part of the top score: (M, M, C, C), 0 for e = c."""
    mass = _voter_grid(model, medians)[1]
    short = score.tabulate(ballots(candidates, model, levels, rule, delta, mu, kappa, power, votes, True), kind)
    n, m = len(candidates), len(medians)
    shares = np.zeros((m, m, n, n))
    for c in range(n):
        for e in range(n):
            if e != c:
                shares[:, :, c, e] = mass @ short[c, e].astype(np.float64) @ mass.T
    return shares / (levels - 1)


def buried_shares(candidates, model: Model, medians, levels: int,
                  rule: score.Rule = score.RANGE, delta: float = score.DELTA, *,
                  mu: float = score.MU, kappa: float = score.KAPPA,
                  power: float = score.POWER, votes: tuple[int, int, int] = score.VOTES) -> np.ndarray:
    """buried[i, j, c, e] = mean part of the top score that the voters with median
    (medians[i], medians[j]) who rank e above c give c (score.given), shape (M, M, C, C):
    what the mean score of c loses where they bury it. 0 for e = c. On the voter grid,
    like unscored_shares."""
    return _pair_shares(score.GIVEN, candidates, model, medians, levels, rule, delta, mu, kappa, power, votes)


def raised_shares(candidates, model: Model, medians, levels: int,
                  rule: score.Rule = score.RANGE, delta: float = score.DELTA, *,
                  mu: float = score.MU, kappa: float = score.KAPPA,
                  power: float = score.POWER, votes: tuple[int, int, int] = score.VOTES) -> np.ndarray:
    """raised[i, j, c, e] = mean part of the top score that the voters with median
    (medians[i], medians[j]) who rank c above e, but neither first, do not give c
    (score.raised), shape (M, M, C, C): what the mean score of c gains where they
    compromise on it. 0 for e = c. On the voter grid, like unscored_shares."""
    return _pair_shares(score.RAISED, candidates, model, medians, levels, rule, delta, mu, kappa, power, votes)


@dataclass(frozen=True, eq=False)
class ScoreGrid:
    """A score ballot on the voter grid of the model, at the medians: what the score
    shares of burying and compromising voters come from when a method asks for them
    (build.strategic.burying, compromising, build.Voters.compared). Whom those voters vote against
    depends on the frontrunners of each point, so the shares are computed for each pair
    of frontrunners, at its points only. The ballots are those kept by order (ballots).
    `cells` (P, 2) are the indices of the medians of the points: the shares at them are
    the products of the rows and columns of the voters' shares of the rectangles they
    need."""

    candidates: np.ndarray
    model: Model
    medians: np.ndarray
    levels: int
    rule: score.Rule = score.RANGE
    delta: float = score.DELTA
    mu: float = score.MU
    kappa: float = score.KAPPA
    power: float = score.POWER
    votes: tuple[int, int, int] = score.VOTES

    @property
    def table(self) -> score.BallotTable:
        return ballots(self.candidates, self.model, self.levels, self.rule, self.delta, self.mu, self.kappa,
                       self.power, self.votes, True)

    @cached_property
    def _pair_points(self) -> dict[int, np.ndarray]:
        """score.tabulate GIVEN and RAISED of the ballots, (C, C, X, Y) each."""
        return {kind: score.tabulate(self.table, kind) for kind in (score.GIVEN, score.RAISED)}

    def _at(self, short, pairs, cells, mask=None) -> np.ndarray:
        """short[c, e] (C, C, X, Y) weighed with the voters of the points `cells` (P, 2),
        for each pair (c, e) of `pairs`: (P, len(pairs)); with `mask` (X, Y), only with
        those of its rectangles (within). Only the rows and columns of the voters' shares
        of the rectangles that the points have are multiplied."""
        mass = _voter_grid(self.model, self.medians)[1]
        rows, at_rows = np.unique(cells[:, 0], return_inverse=True)
        columns, at_columns = np.unique(cells[:, 1], return_inverse=True)
        left, right = mass[rows], mass[columns].T
        out = np.empty((len(cells), len(pairs)))
        for k, (c, e) in enumerate(pairs):
            part = short[c, e].astype(np.float64) if mask is None else short[c, e] * mask
            out[:, k] = (left @ part @ right)[at_rows, at_columns]
        return out

    def within(self, mask: np.ndarray) -> "_Within":
        """The grid of the voters of the rectangles of `mask` (X, Y) only (strip_masks):
        those of a strip, from the same tables."""
        return _Within(self, mask)

    def taken(self, a: int, b: int, cells: np.ndarray, mask=None) -> np.ndarray:
        """(P, 2): the part of the top score that the voters of each point who rank b above
        a give a, and those who rank a above b give b (buried_shares): what burying
        takes back."""
        return self._at(self._pair_points[score.GIVEN], ((a, b), (b, a)), cells, mask) / (self.levels - 1)

    def added(self, a: int, b: int, cells: np.ndarray, mask=None) -> np.ndarray:
        """(P, 2): the part of the top score that the voters of each point who rank a above
        b, but neither first, do not give a, and likewise for b (raised_shares): what
        compromising adds."""
        return self._at(self._pair_points[score.RAISED], ((a, b), (b, a)), cells, mask) / (self.levels - 1)

    @cached_property
    def _moved_grades(self) -> dict:
        """score.moved_grades of the ballots, by frontrunners: burial and compromise
        against them read one table each."""
        return {}

    def moved_grades(self, a: int, b: int, cells: np.ndarray, mask=None) -> np.ndarray:
        """(2, P, 2, levels): the share of the voters of each point at each score of a and
        b of those a strategy against them moves (score.moved_grades): [0] who rank the
        other frontrunner above it, whom burying gives it 0, and [1] who rank it above the
        other, neither first, whom compromising gives it the top score."""
        if (a, b) not in self._moved_grades:
            self._moved_grades.clear()  # the frontrunners of other points do not come back
            self._moved_grades[a, b] = score.moved_grades(self.table, a, b)
        short = self._moved_grades[a, b].reshape(1, -1, *self.table.shape)
        values = self._at(short, [(0, row) for row in range(short.shape[1])], cells, mask)
        return np.moveaxis(values.reshape(len(cells), 2, 2, self.levels), 1, 0)

    def third_grades(self, a: int, b: int, third: int, cells: np.ndarray, mask=None) -> np.ndarray:
        """(2, P, levels): the share of the voters of each point at each score of a third
        candidate, of those who bury a [0] and those who bury b [1] (score.third_grades)."""
        short = score.third_grades(self.table, a, b, third).reshape(1, -1, *self.table.shape)
        values = self._at(short, [(0, row) for row in range(short.shape[1])], cells, mask)
        return np.moveaxis(values.reshape(len(cells), 2, self.levels), 1, 0)

    def moved(self, a: int, b: int, bury: float | tuple[float, float], compromise: float, cells: np.ndarray,
              tie_weight: float = 0.0, thirds: score.Thirds = (None, None), mask=None) -> np.ndarray:
        """(P, C, C): how much the score comparisons of the voters of each point
        move where `bury` of them bury and `compromise` of them compromise against the
        frontrunners a and b (score.moved_comparisons); only the pairs with a or b, or with
        one of `thirds`, move."""
        short = score.moved_comparisons(self.table, a, b, bury, compromise, tie_weight, thirds)
        n = len(self.candidates)
        moving = {a, b, *(third[0] for third in thirds if third)}
        pairs = [(c, e) for c in range(n) for e in range(c + 1, n) if c in moving or e in moving]
        values = self._at(short, pairs, cells, mask)
        moved = np.zeros((len(cells), n, n))
        for k, (c, e) in enumerate(pairs):
            moved[:, c, e], moved[:, e, c] = values[:, k], -values[:, k]
        return moved


@dataclass(frozen=True, eq=False)
class _Within:
    """A ScoreGrid of the voters of the rectangles of `mask` only (ScoreGrid.within):
    the ballots of a strip of the voters (build.voters.Striped)."""

    grid: ScoreGrid
    mask: np.ndarray

    def taken(self, a: int, b: int, cells: np.ndarray) -> np.ndarray:
        return self.grid.taken(a, b, cells, self.mask)

    def added(self, a: int, b: int, cells: np.ndarray) -> np.ndarray:
        return self.grid.added(a, b, cells, self.mask)

    def moved_grades(self, a: int, b: int, cells: np.ndarray) -> np.ndarray:
        return self.grid.moved_grades(a, b, cells, self.mask)

    def third_grades(self, a: int, b: int, third: int, cells: np.ndarray) -> np.ndarray:
        return self.grid.third_grades(a, b, third, cells, self.mask)

    def moved(self, a: int, b: int, bury: float | tuple[float, float], compromise: float, cells: np.ndarray,
              tie_weight: float = 0.0, thirds: score.Thirds = (None, None)) -> np.ndarray:
        return self.grid.moved(a, b, bury, compromise, cells, tie_weight, thirds, self.mask)
