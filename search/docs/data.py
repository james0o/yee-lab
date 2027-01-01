"""The data of search.typ, written to data.json: the configurations of every set, the
empty strip of the geometric diagram by deviation, the complexity of the methods of the
web UI's rows, and their scores on the test set (from the test maps of a run's directory).

    cd search && uv run python docs/data.py runs/2026-10-27-conditional/maps
"""

import json
import sys
from pathlib import Path

import numpy as np

from yeelab.build import Coarse, Conditional, Highest, Score, ScoreComparisons, Tally, Unbeaten
from yeelab.build.methods import FOUND, METHODS, score_ballot

from yeesearch.conditional import Space, leaves
from yeesearch.complexity import complexity, description
from yeesearch.configs import SETS, empty_strip, inside
from yeesearch.definitions import OPERATIONS
from yeesearch.evaluate import NODE_COST, SCENARIOS, trimmed, weighed
from yeesearch.grammar import distinct_size, size
from yeesearch.primitives import MapStore

SHOWN = ("star", "minimax_score", "star_two_round", "mj", "gmj", "gmj_second_round", "minimax_gmj_second_round",
         "two_round", "irv", "fptp", *FOUND)
EXAMPLES = ("fptp", "dac", "score", "star", "schulze", "search_1", "search_7", "search_5", "adhoc")


def kind(name: str) -> str:
    if name.startswith(("random", "ood-")):
        return "ood" if name.startswith("ood-") else "random"
    return "hand"


def examples() -> dict:
    """The methods of the table of complexities, and chains of one step: where the score of Coarse of so many
    groups and the comparisons of the scores agree their winner, else the next step, at last the score."""
    compared, chains, chain = Unbeaten(ScoreComparisons(score_ballot)), {}, METHODS["score"]
    for steps, levels in enumerate((6, 3, 2), 1):
        winner = Highest(Tally(Coarse(Score(6, power=1.5, fixed=True), levels=levels)))
        chain = Conditional(winner == compared, winner, chain)
        chains[f"{steps} step{'s' * (steps > 1)}"] = chain
    return {name: METHODS[name] for name in EXAMPLES} | chains


def configurations() -> dict:
    out = {}
    for set_name, make in SETS.items():
        out[set_name] = [{"name": c.name, "kind": kind(c.name), "deviation": c.deviation,
                          "candidates": [list(point) for point in c.candidates]} for c in make()]
    return out


def dropped() -> dict:
    """The configurations the wall rule leaves out, by set: drawn again without it."""
    import yeesearch.configs as configs

    keep = configs._inside
    configs._inside = lambda found: found
    try:
        every = {name: make() for name, make in SETS.items()}
    finally:
        configs._inside = keep
    return {name: [c.name for c in found if not inside(c)] for name, found in every.items()}


def scores(maps: Path) -> dict:
    store = MapStore.of(maps, "test", 32)
    sources = {name: repr(METHODS[name]) for name in SHOWN}
    store.compute(list(sources.values()))
    space = Space(store, list(sources.values()))
    reference = weighed(space.score(sources["star_two_round"])["errors"])
    out = {}
    for name, source in sources.items():
        score = space.score(source)
        each = weighed(score["errors"])
        kept = trimmed(each)
        out[name] = {scenario: float(np.mean(np.array(score["errors"][scenario])[kept])) for scenario in SCENARIOS} | {
            "J": score["J"], "raw": score["J"] - NODE_COST * score["size"], "size": score["size"],
            "better": float(np.mean(each < reference - 1e-9)), "worse": float(np.mean(each > reference + 1e-9))}
    return out


if __name__ == "__main__":
    maps = Path(sys.argv[1])
    data = {"sets": configurations(), "dropped": dropped(),
            "strip": {f"{d:g}": round(empty_strip(d), 3) for d in (0.05, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4)},
            "complexity": {name: {"blocks": size(method), "distinct": distinct_size(method),
                                  **dict(zip(("words", "operations"), description(method))),
                                  "complexity": complexity(method)} for name, method in examples().items()},
            "operations": sorted(OPERATIONS.items(), key=lambda item: (item[1], item[0])),
            "methods": {name: repr(METHODS[name]) for name in SHOWN},
            "scores": scores(maps)}
    Path(__file__).with_name("data.json").write_text(json.dumps(data, indent=1))
    print("data.json:", {name: len(found) for name, found in data["sets"].items()}, "dropped",
          {name: len(found) for name, found in data["dropped"].items()})
