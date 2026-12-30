"""The methods where 0 to 100 % of the voters bury, on the test set, written to burial.json
for search.typ (about half an hour on 4 cores).

    cd search && uv run python docs/burial.py
"""

import json
from pathlib import Path

from yeelab.build.methods import METHODS

from yeesearch.configs import SETS
from yeesearch.evaluate import SCENARIOS, objective
from yeesearch.pool import Workers

SHARES = tuple(k / 10 for k in range(1, 11))
SHOWN = ("search_11", "minimax_score", "search_10", "search_9", "search_8", "star", "gmj", "mj", "score", "minimax",
         "borda", "irv", "two_round", "fptp")


def measure(indices) -> dict:
    """{method: {J and its parts: [at each share, 0 first]}} on these configurations of the test set."""
    sources = {name: repr(METHODS[name]) for name in SHOWN}
    workers = Workers()
    found = [result for _, result in workers.configs("test", 32, dict.fromkeys(indices, list(sources.values())), SHARES)]
    workers.close()
    out = {}
    for name, source in sources.items():
        sincere = [each[source][str(SHARES[0])]["sincere"] for each in found]
        rows = [objective(METHODS[name], dict.fromkeys(SCENARIOS, sincere))]
        rows += [objective(METHODS[name], {scenario: [each[source][str(share)][scenario] for each in found]
                                           for scenario in SCENARIOS}) for share in SHARES]
        out[name] = {key: [row[key] for row in rows] for key in ("J", "sincere", "both", "answered", "size")}
    return out


if __name__ == "__main__":
    data = {"shares": (0, *SHARES), "methods": measure(range(len(SETS["test"]())))}
    Path(__file__).with_name("burial.json").write_text(json.dumps(data, indent=1))
