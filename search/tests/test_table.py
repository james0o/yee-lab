import ast

from yeesearch.pool import append_jsonl
from yeesearch.table import COLUMNS, row, short, write_table


def test_short_names_whole_subtrees_longest_first():
    assert short("Highest(Tally(Plurality()))") == "fptp"
    assert short("Unbeaten(Margins(Pairwise()), among=Highest(Tally(Plurality()), n=2))") == "two_round"
    assert short("Highest(Tally(Plurality()), n=2)") == "top2"  # not fptp: n=2 is inside its brackets
    assert short("Unbeaten(StrongestPaths(Margins(Pairwise())))") == "schulze"
    assert short("Highest(Weakest(Margins(Pairwise())), n=3)") == "Highest(Weakest(margins), n=3)"


def test_table_is_python_best_first(tmp_path):
    """Also of a run of before 2026-12-28, with one burial error."""
    with append_jsonl(tmp_path / "evals.jsonl") as file:
        file.write('{"method": "Highest(Tally(Plurality()))", "J": 0.1, "sincere": 0.1, "burial": 0.1, "size": 2}\n')
        file.write('{"method": "Highest(Tally(BordaCount()))", "J": 0.05, "sincere": 0.05, "both": 0.06, "answered": 0.04, '
                   '"size": 2}\n')
        file.write('{"method": "Undecided()", "J": Infinity, "error": "failed"}\n')
    out = tmp_path / "methods.py"
    assert write_table([tmp_path], out) == 3
    text = out.read_text()
    ast.parse(text)
    rows = [line for line in text.splitlines() if line.startswith("(")]
    assert row(rows[0]) == (["0.050000", "0.050000", "0.060000", "0.040000", "2.00"], "borda")
    assert row(rows[1]) == (["0.100000", "0.100000", "0.100000", "None", "2.00"], "fptp")
    assert rows[2].startswith("(     inf")
    old = row("(0.012780, 0.009001, 0.013373,   5, Unbeaten(cmp6, among=Highest(Tally(score6), n=2)))")
    assert len(COLUMNS[len(old[0])]) == 4 and old[1] == "Unbeaten(cmp6, among=Highest(Tally(score6), n=2))"
    assert write_table([tmp_path], out, max_j=0.07) == 1
