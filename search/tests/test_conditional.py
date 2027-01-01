import copy
import itertools

import numpy as np
import pytest

from yeelab.build import CoarseTrim, Highest, Tally, Unbeaten
from yeelab.build.methods import METHODS

from yeesearch import configs, grammar
from yeesearch.complexity import complexity
from yeesearch.conditional import (BLOCK, COSTS, Chains, Conditions, SamePairs, Search, Space, block, combined,
                                   distinct, joins, simple)
from yeesearch.evaluate import NODE_COST, SCENARIOS, Prepared, errors, objective
from yeesearch.finals import Finals, duels
from yeesearch.grammar import COARSE_BALLOTS, build_method, coarse_probes, from_block, size
from yeesearch.pool import parse
from yeesearch.primitives import MapStore, config_maps, enumerated, trees

GRID = 8
COUNT = 4  # configurations of the training set
SOURCES = [repr(METHODS[name]) for name in ("fptp", "two_round", "score", "condorcet", "mj", "irv", "star", "dac",
                                            "koth")]
DAC_TOO = "Highest(Tally(Plurality()), among=DescendingCoalitions())"  # DAC everywhere
FPTP, TWO, SCORE, CONDORCET, MJ, IRV, STAR, DAC, KOTH = SOURCES


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    store = MapStore(tmp_path_factory.mktemp("maps"), "train", GRID, count=COUNT)
    sources = SOURCES + [DAC_TOO] + duels(store)
    for k in range(COUNT):
        store.add(k, sources, config_maps("train", k, GRID, sources, measures=True))
    return store


def test_the_workers_have_the_voters_of_the_process_that_starts_them(store, tmp_path, monkeypatch):
    """Voters with powers of their own (yee-search --power-width): their maps are kept apart
    from the others, and are those that this process finds for them."""
    others = MapStore.of(tmp_path, "train", GRID).path
    monkeypatch.setattr(configs, "POWER_WIDTH", 0.8)
    path = MapStore.of(tmp_path, "train", GRID).path
    own = MapStore(path, "train", GRID, count=1)
    own.compute([MJ, SCORE], workers=1, log=lambda text: None)
    maps = own.stacked([MJ, SCORE])[0][:, :, 0]
    np.testing.assert_array_equal(maps, config_maps("train", 0, GRID, [MJ, SCORE], measures=False)["maps"])
    assert path != others and (maps != store.stacked([MJ, SCORE])[0][:, :, 0]).any()


@pytest.fixture(scope="module")
def prepared(store):
    return [Prepared.of(config, GRID) for config in store.configs]


@pytest.fixture(scope="module")
def space(store):
    return Space(store, SOURCES)


TREES = [
    ("if", ("elects", CONDORCET), CONDORCET, SCORE),
    ("if", ("above", 0, 0.4), FPTP, TWO),  # Top(Tally(Plurality())) > 0.4
    ("if", ("below", 9, 0.05), STAR, MJ),  # Lead(Tally(Score(6))) < 0.05
    ("if", ("same", FPTP, TWO), SCORE, CONDORCET),
    ("if", ("differ", MJ, SCORE), KOTH, IRV),
    ("if", ("and", ("same", FPTP, SCORE), ("below", 5, 0.3)), FPTP, STAR),
    ("if", ("same", CONDORCET, TWO), ("if", ("elects", CONDORCET), CONDORCET, MJ), ("if", ("above", 7, 0.2), STAR, DAC)),
]


@pytest.mark.parametrize("tree", TREES, ids=range(len(TREES)))
def test_maps_compose_as_the_blocks_run(space, prepared, tree):
    """The winners of a Conditional from the maps of its primitives, in every scenario,
    are those of its block run on the voters, buried by Burial itself: burial is pointwise."""
    assert_composed(space, prepared, tree)


def assert_composed(space, prepared, tree):
    composed = space.winners(space.map_of(tree))
    for k, p in enumerate(prepared):
        for scenario, winner in zip(SCENARIOS, p.winners(block(tree)).values()):
            np.testing.assert_array_equal(composed[SCENARIOS.index(scenario), k], np.concatenate(winner), err_msg=scenario)


@pytest.mark.parametrize("tree", [TREES[0], TREES[5], TREES[6], STAR], ids=range(4))
def test_score_from_the_maps_is_the_objective(space, prepared, tree):
    method = block(tree)
    direct = objective(method, errors(method, prepared))
    fast = space.score(tree)
    assert fast["J"] == pytest.approx(direct["J"], rel=1e-12)
    assert fast["size"] == direct["size"] == complexity(method)
    assert all(fast[part] == pytest.approx(direct[part]) for part in ("sincere", "both", "answered"))


def test_the_search_pays_for_a_shared_block_once(space):
    """What the search charges is the complexity, but for what repeats another part with a change."""
    for tree in TREES[:6]:  # one level: the last is nested
        assert complexity(block(tree)) == pytest.approx(screened(tree, space), abs=0.02)


def screened(tree, space) -> float:
    """The size the search charges a Conditional with: what its condition and branches have, once
    each (Space.pieces), and what each pays for beside that."""
    has, cost = space.pieces
    rows = space.reads(tree[1]) + [space.index[item] for item in tree[2:]]
    return BLOCK * (1 + joins(tree[1])) + has[rows].any(axis=0) @ cost + space.rest[rows].sum()


def products(tree, search) -> float:
    """The J that the products add up for a Conditional: with the size the search charges,
    each branch losing in every state what it does where the condition takes it there."""
    space = search.space
    lost = np.where(space.mask_of(tree[1]), *(search.losses(space.map_of(branch)[None])[0] for branch in tree[2:]))
    return (lost * search.share).sum() + NODE_COST * screened(tree, space)


def test_the_search_finds_the_best_pair_of_every_condition(space):
    """The matrix product picks for every condition the A != B of the least J, as
    adding up every pair would, by J (paying for a shared block once) and without the cost of the size.
    The sums over the points are J itself for the best item, and near it for the others (Search.linear)."""
    search = Search(space)
    np.testing.assert_allclose(search.J, [space.score(item)["J"] for item in space.items], rtol=1e-9)
    added, best = search.constant + search.total + NODE_COST * space.sizes, search.J.argmin()
    assert added[best] == pytest.approx(search.J[best], rel=1e-6)
    np.testing.assert_allclose(added, search.J, rtol=0.1)
    first = simple(search).unique()
    same = SamePairs(search, 40).unique()
    both = combined(search, [same[k] for k in range(min(6, len(same)))])
    for conditions in (first, same, both):
        pools, best = search.run(conditions)
        for k in range(0, len(conditions), max(1, len(conditions) // 8)):
            scores = [products(("if", conditions[k], a, b), search) for a, b in itertools.permutations(space.items, 2)]
            assert best[k] == pytest.approx(min(scores), abs=1e-5)
        for name, cost in COSTS.items():
            pool = pools[name]
            tree = ("if", conditions[int(pool.condition[0])], space.items[pool.a[0]], space.items[pool.b[0]])
            assert pool.J[0] == pytest.approx(products(tree, search) - (NODE_COST - cost) * screened(tree, space),
                                              abs=1e-5)


def test_finals_are_scored_as_their_blocks_and_the_best_is_found(space, prepared):
    """What the maps and the duels of every two candidates give for a final of two methods is what Unbeaten
    among their winners errs, run on the voters; and best() has the least J of all of them."""
    finals, pairs, least = Finals(space), np.array(list(itertools.combinations(range(len(SOURCES)), 2))), []
    for n, comparison in enumerate(grammar.comparisons()):
        methods = [Unbeaten(comparison, among=block(SOURCES[a]) | block(SOURCES[b])) for a, b in pairs]
        J = finals.errors(n, pairs) + NODE_COST * np.array([complexity(method) for method in methods])
        for k in range(n, len(pairs), 9):
            assert J[k] == pytest.approx(objective(methods[k], errors(methods[k], prepared))["J"], rel=1e-12)
        least.append((J.min(), repr(methods[J.argmin()])))
    assert finals.best(3)[0] == min(least)[1]


def test_alike_methods_are_one_primitive(store):
    kept, alias = distinct(store, SOURCES + [DAC_TOO])
    assert DAC in kept and DAC_TOO not in kept and alias[DAC_TOO] == DAC
    assert len(kept) == len(SOURCES)
    small = copy.copy(store)
    small.rows, small.maps = list(store.rows), list(store.maps)
    small.keep(kept)
    np.testing.assert_array_equal(small.stacked(kept)[0], store.stacked(kept)[0])
    assert all(DAC_TOO not in rows and len(maps) == len(kept) for rows, maps in zip(small.rows, small.maps))


def test_unique_conditions_drop_the_alike_and_the_constant(space):
    search = Search(space)
    conditions = Conditions(search, [("same", FPTP, TWO), ("differ", FPTP, TWO), ("same", FPTP, TWO),
                                     ("above", 0, 0.0)])
    unique = conditions.unique()
    assert unique.trees[:2] == [("same", FPTP, TWO), ("differ", FPTP, TWO)]
    assert ("above", 0, 0.0) not in unique.trees  # some first choices everywhere: always true


def test_enumeration_is_every_tree_by_its_blocks():
    memo = {}
    for blocks in range(1, 7):
        for node in trees("method", blocks, memo):
            assert size(build_method(node)) == blocks
    assert len(enumerated(5)) == 1 + 29 + 34 + 15
    assert len(set(enumerated(6))) == len(enumerated(6))


def test_a_has_winner_condition_composes_from_its_map(tmp_path, prepared):
    """The map of a condition (primitives.Holds) gives the Conditional of `holds` as the
    blocks run, in every scenario; the condition is no primitive of the search, only a
    condition of it, never negated in an &."""
    probes = coarse_probes([TWO, FPTP])
    assert probes == [repr(CoarseTrim(COARSE_BALLOTS[levels]).has_winner(METHODS[name]))
                      for name in ("two_round", "fptp") for levels in (3, 6)]
    store = MapStore(tmp_path, "train", GRID, count=COUNT)
    for k in range(COUNT):
        store.add(k, SOURCES + probes, config_maps("train", k, GRID, SOURCES + probes, measures=True))
    space = Space(store, SOURCES, probes=probes)
    assert_composed(space, prepared, ("if", ("holds", probes[0]), TWO, CONDORCET))
    search = Search(space)
    first = simple(search)
    assert ("holds", probes[0]) in first.trees and probes[0] not in search.space.items
    assert Conditions(search, [("holds", probes[0])]).sizes[0] == pytest.approx(complexity(parse(probes[0])), abs=0.01)
    both = combined(search, [("holds", probes[0]), ("same", FPTP, TWO)])
    assert both.trees == [("and", ("holds", probes[0]), ("same", FPTP, TWO)),
                          ("and", ("holds", probes[0]), ("differ", FPTP, TWO))]


def test_chains_repeat_one_step_and_add_up(tmp_path, whole_grammar):
    """What Chains adds up for a chain is what its steps lose one after another, and the coarse grammar
    builds each chain, as deep as one Conditional."""
    grammar.restrict_to_coarse()
    sources = [repr(METHODS[name]) for name in ("fptp", "two_round", "condorcet")] + [
        repr(Highest(Tally(COARSE_BALLOTS[levels], trim=trim))) for levels, trim in
        ((2, 0), (3, 0), (3, 25), (6, 0), (6, 25), (6, 45))]
    store = MapStore(tmp_path, "train", GRID, count=COUNT)
    for k in range(COUNT):
        store.add(k, sources, config_maps("train", k, GRID, sources, measures=True))
    search = Search(Space(store, sources))
    same = SamePairs(search)
    chains = Chains(search, {"same": (same, *search.run(same))})
    pool = chains.run()

    def lost(tree, left):
        if isinstance(tree, str):
            return left @ search.L[search.space.index[tree]]
        here = search.mask(tree[1])
        return lost(tree[2], left * here) + lost(tree[3], left * ~here)

    def steps(tree):
        return 0 if isinstance(tree, str) else 1 + steps(tree[3])

    for k in range(0, len(pool.J), max(1, len(pool.J) // 40)):
        tree = chains.tree(int(pool.condition[k]))
        assert pool.raw[k] == pytest.approx(search.constant + lost(tree, np.ones(search.L.shape[1])), abs=1e-5)
        node = from_block(block(tree))
        assert grammar.valid(node) and grammar.nesting(node) == 1 and steps(tree) >= 2
    assert max(map(steps, chains.trees)) > grammar.PLAIN_NESTING
