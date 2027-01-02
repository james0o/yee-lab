"""S, SJ, B and BJ (yeesearch.distinct) of a few methods on the test set and 228 new configurations,
written to distinct.json for search.typ (about ten minutes on 4 cores).

    cd search && uv run python docs/distinct.py
"""

import json
from pathlib import Path

from yeelab.build.methods import METHODS

from yeesearch.distinct import configurations, measured, summary

SHOWN = ("minimax_score", "star", "search_11", "gmj", "score")


if __name__ == "__main__":
    found = measured([METHODS[name] for name in SHOWN], configurations())
    data = {"configurations": len(found), "test": len(configurations("test")),
            "methods": {name: summary(found[:, k]) for k, name in enumerate(SHOWN)}}
    Path(__file__).with_name("distinct.json").write_text(json.dumps(data, indent=1))
