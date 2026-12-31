"""The methods where 0 to 100 % of the voters bury, the same share in every election or a random
one of that mean, on the test set, written to burial.json for search.typ (about half an hour
on 4 cores).

    cd search && uv run python docs/burial.py
"""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import betainc

from yeelab.build.methods import METHODS

from yeesearch.configs import SETS
from yeesearch.evaluate import BURYING, SCENARIOS, objective
from yeesearch.pool import Workers

SHARES = tuple(k / 10 for k in range(1, 11))
MEANS = tuple(k / 20 for k in range(21))  # of the random share
SHOWN = ("search_12", "search_11", "minimax_score", "search_10", "search_9", "search_8", "star", "gmj", "mj", "score", "minimax",
         "borda", "irv", "two_round", "fptp")


def spread(mean: float) -> np.ndarray:
    """The weights of the errors at the shares 0 and SHARES in their mean over a random share: of the
    Beta distribution whose two parameters add up to those of BURYING, so that it is that at its mean.
    Between the shares the errors go by a smooth curve through them."""
    if mean in (0, 1):
        return np.eye(len(SHARES) + 1)[-int(mean)]
    total = BURYING[0] * (1 - BURYING[0]) / BURYING[1] ** 2 - 1
    edges = np.linspace(0, 1, 2001)
    part = np.diff(betainc(mean * total, (1 - mean) * total, edges))
    return part @ PchipInterpolator((0, *SHARES), np.eye(len(SHARES) + 1))((edges[1:] + edges[:-1]) / 2)


def curves(method, errors: np.ndarray) -> dict:
    """{"fixed": {J and its parts: [at the shares 0 and SHARES]}, "random": {...: [at MEANS]}} from the
    errors (shares, scenarios, configurations)."""
    def rows(each):
        found = [objective(method, dict(zip(SCENARIOS, e.tolist()))) for e in each]
        return {key: [row[key] for row in found] for key in ("J", "sincere", "both", "answered", "size")}

    return {"fixed": rows(errors), "random": rows([np.tensordot(spread(mean), errors, 1) for mean in MEANS])}


def measure(indices) -> dict:
    """{method: curves()} on these configurations of the test set."""
    sources = {name: repr(METHODS[name]) for name in SHOWN}
    workers = Workers()
    found = [result for _, result in workers.configs("test", 32, dict.fromkeys(indices, list(sources.values())), SHARES)]
    workers.close()
    out = {}
    for name, source in sources.items():
        errors = [[[each[source][str(share)][scenario] for each in found] for scenario in SCENARIOS] for share in SHARES]
        sincere = [errors[0][SCENARIOS.index("sincere")]] * len(SCENARIOS)  # where no one buries
        out[name] = curves(METHODS[name], np.array([sincere, *errors]))
    return out


if __name__ == "__main__":
    data = {"shares": (0, *SHARES), "means": MEANS, "methods": measure(range(len(SETS["test"]())))}
    Path(__file__).with_name("burial.json").write_text(json.dumps(data, indent=1))
