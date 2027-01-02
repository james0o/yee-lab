# yee-search

Searches for voting methods built from yee-lab's blocks that stay close to the nearest
candidate both when everyone votes sincerely and when some of the voters bury, by more
than one model of how they would.

A separate uv project with its own lock and venv, so that yee-lab itself does not depend
on what the search needs.

```sh
cd search
uv run yee-search gp --out runs/first --hours 10      # overnight; the same --out continues a run
uv run yee-search report runs/first                   # the best methods and the known ones on the test set
uv run yee-search score 'Unbeaten(StrongestPaths(Margins(Pairwise())))'
uv run yee-search distinct star gmj                   # S, SJ, B and BJ: does a method tempt voters to tell everybody apart?
uv run yee-search table runs/first                        # every method it scored, written short, in runs/first/methods.py
uv run yee-search find runs/first nanson among=top2       # those of them that hold both, best first, highlighted
uv run yee-search grids                               # does the coarse training grid order methods as a fine one?
uv run yee-search conditional --out runs/cond         # every Conditional(c, A, B) and final of two of the small methods, from their maps
uv run yee-search --power-width 0 conditional --out runs/one   # the same with one power for the score ballots of all voters
./night.sh 06:00                                      # a night: the Conditionals, then gp from their best, then the report
./night.sh 06:00 4 plain                              # the same over methods simple to explain only (--plain)
./night.sh 06:00 4 anchored                           # scored methods and burial-resistant anchors, joined by Conditionals and runoffs (--anchored)
```

What is scored, on which configurations and how the searches work: `docs/search.pdf`
(`typst compile docs/search.typ`, its data from `uv run python docs/data.py <maps>`,
`docs/burial.py` and `docs/distinct.py`).

A run directory holds `evals.jsonl` (every method scored on the training set),
`validation.jsonl`, `generations.jsonl`, `hall.json` and the report.

`conditional` enumerates every method of the grammar up to 8 blocks, computes once where
each one elects whom on every configuration (by sincere and by tactical votes), and scores
every Conditional and every final of two of them from those maps (`yeesearch.conditional`,
`yeesearch.finals`); its directory
holds the maps, `train.json`, `validation.json`, the test report and `summary.md`.
