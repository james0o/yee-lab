import json
import math

import pytest

from yeelab.build.methods import METHODS

from yeesearch.pool import Archive, Workers


@pytest.fixture(scope="module")
def scorer():
    """A worker that prepares the training set when it starts, which takes far longer than
    the time limit of a method: it must not count against it."""
    scorer = Workers(workers=1, timeout=5, prepared=(("train", 8),))
    yield scorer
    scorer.close()


def test_scores_are_archived(scorer, tmp_path):
    archive = Archive(tmp_path / "evals.jsonl")
    sources = [repr(METHODS["fptp"]), repr(METHODS["schulze"])]
    results = scorer.methods(sources, "train", 8, archive)
    archive.close()
    fptp, schulze = (results[source] for source in sources)
    assert schulze["J"] < fptp["J"] < math.inf and fptp["seconds"] < 5
    assert len(fptp["errors"]["sincere"]) == 20
    again = Archive(tmp_path / "evals.jsonl")
    assert again[sources[0]]["J"] == fptp["J"]
    again.close()


def test_a_failing_method_scores_inf(scorer):
    result = scorer.methods(["Highest(Tally(Plurality()), n=2)"], "train", 8, Archive())
    entry = result["Highest(Tally(Plurality()), n=2)"]
    assert entry["J"] == math.inf and "not a winner" in entry["error"]
    assert json.loads(json.dumps(entry))["J"] == math.inf


def test_a_method_over_its_time_scores_inf():
    """The worker is killed: preparing the training set alone takes longer than this."""
    scorer = Workers(workers=1, timeout=0.5)
    try:
        result = scorer.methods([repr(METHODS["star"])], "train", 32, Archive())[repr(METHODS["star"])]
    finally:
        scorer.close()
    assert result["J"] == math.inf and "over" in result["error"]
