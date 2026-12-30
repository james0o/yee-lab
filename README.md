# YeeLab

A Yee diagram compares voting methods. Candidates are fixed points $c_1, \dots, c_C$ in the unit square $[0,1]^2$. The square is split into $n \times n$ pixels, and every pixel is its own election:

- the voters of the pixel are spread around the pixel centre $m$,
- every voter ranks the candidates by distance (closest first),
- the pixel is coloured by the winner of that election.

![The web UI: IRV with five candidates, Beta voters and pixels at their geometric median](docs/figures/ui.png)

## What is different here

In the original Yee diagram the voters of a pixel are normal, $\mathcal{N}(m, \sigma^2 I)$, so some of them end up outside the square. Here each coordinate is Beta distributed instead, so every voter stays inside the square:

$$X \sim \text{Beta}(a, b), \qquad Y \sim \text{Beta}(a', b'), \qquad X, Y \text{ independent.}$$

$(a, b)$ are chosen per pixel so that

1. the pixel centre is the **median**: $F(m; a, b) = \tfrac12$,
2. the spread is the same for every pixel: $\sqrt{\mathbb{E}(X - m)^2}$ equals its value at the centre pixel, where $\mathbb{E}|X - \tfrac12| = D$.

$D$ is the model's deviation parameter and the *Deviation* slider of the UI (default $0.2$).

Why it matters: with normal voters every Condorcet method draws exactly the Voronoi diagram of the candidates. With Beta voters the median is a median only along the axes, so the skew of the distribution decides diagonal head-to-head races. Condorcet regions get pulled towards the centre and Condorcet cycles appear.

Voting methods: FPTP, IRV, Borda, Schulze, and `condorcet`, which marks pixels without a Condorcet winner in black. Baldwin, Nanson, Minimax, Black (the Condorcet winner, otherwise Borda) and approval voting are in the web UI only, where every method is [built from blocks](#methods-from-blocks). How the ranking probabilities are computed (exactly, without sampling voters) is described in [docs/math.pdf](docs/math.pdf).

## Running it

Requires [uv](https://docs.astral.sh/uv/).

### Documentation figures

[docs/figures.py](docs/figures.py) regenerates the figures of [docs/math.pdf](docs/math.pdf)
as PNG. Yee diagrams are drawn from the same margin-traced regions as the web UI:

```sh
uv run python docs/figures.py
```

To export an individual diagram independently as PNG (the default) or SVG:

```sh
uv run python -m yeelab.plot --method irv
uv run python -m yeelab.plot --method irv --format svg --output irv.svg
```

Pass `--svg` as a short form of `--format svg`. The default output is `irv.png`;
`--output` chooses a different path.

### Web UI

```sh
uv run fastapi dev
```

Then open http://127.0.0.1:8000. [yeelab/web/app.py](src/yeelab/web/app.py) serves the page in [yeelab/web/ui/index.html](src/yeelab/web/ui/index.html) and computes the diagrams. The diagram is drawn as curves, not pixels: the backend returns the region of every winner as polygons (`POST /api/regions`). It computes only the shares the method needs, caches everything a drag does not change, runs the hot loops as compiled [numba](https://numba.pydata.org/) kernels, and traces each border as the zero set of the winner's margin. The details are in the last chapter of [docs/math.pdf](docs/math.pdf). The very first start compiles the kernels, which takes a few seconds; numba caches them afterwards.

- **Candidates:** drag one to move it, click empty space to add one (up to 8), right-click to remove one. The diagram follows the drag, typically within 5–40 ms; IRV with 8 candidates, which needs every ranking cell, within about 0.1–0.2 s.
- **Method:** in rows by family: first choices and runoffs (FPTP, Two-round, Three-round, IRV, DAC, Bucklin), Borda (Borda, Baldwin, Nanson), Condorcet (Condorcet, Schulze, Minimax, Black, King of the hill, Resistant Condorcet), Score (Score, STAR, Score minimax, System321, D21, D20), median and trimmed scores (Majority judgment, Graduated MJ, Majority judgment's quantiles 40 % and 60 %, Trimmed mean, Low-trimmed mean, Score 6 → 3 and 6 → 2); then the sketches built by hand in [methods.py](src/yeelab/build/methods.py), the methods found by the search, and Voronoi (no voters, the reference). The tooltip of a method says what it does and which blocks it is built from.
- **Score categories** and **Score power p** (Score, Majority judgment and STAR; D21 only the power): the number of scores on a ballot, 2 (approval) to 11, and how sparingly the top scores are given, $p$ from 1 (in proportion to the distance) to 2, by default 1.5.
- **Voters' p differ by:** every voter has a $p$ of their own, lognormal with the slider above as the median and this as the standard deviation of $\ln p$, by default 0.3 (two thirds of the voters have $p$ from 1.11 to 2.02). 0 is one $p$ for all.
- **Runoff tie weight** (STAR and other methods using score comparisons): how much a voter who gave two runoff candidates the same score counts by their ordinal preference, from 0 (STAR abstention, the default) to 1 (ordinary pairwise runoff). A method that sets a weight itself (Search 7 to 7.3) keeps it.
- **Bullet voters**, **Burying voters** and **Compromising voters:** the share of the voters who vote strategically, all 0 (every voter sincere) at first ([docs/math.pdf](docs/math.pdf), chapter "Strategic voting"). The last two vote against the two frontrunners.
  - **Bullet voters** rank their first choice first and all other candidates equal below it.
  - **Burying voters**, a share of the others, rank last the frontrunner they like less (on a score ballot: 0). The buttons below the slider say where:
    - **Both camps** (the default): the voters of both frontrunners, everywhere, also where that elects a third candidate they like less.
    - **Only if it pays:** only the voters of the losing frontrunner, and only where theirs then wins.
    - **Answered:** the same, but the voters of the winning one bury back where that keeps its win, so burial pays only where no such answer helps.
  - **Compromising voters**, a share of the others, rank first the frontrunner they like more if neither is their first choice (on a score ballot: the top score). Some voters bury and compromise both.
  - **Frontrunners:** the poll of the sincere voters that names the two. **First choices** (the default): the most first choices, whatever the method. **Method's own count:** the two ahead by the count of the method itself: the highest mean scores for Score, the highest medians for Majority judgment, the last two left in an elimination (IRV, Baldwin, Nanson), the finalists of a runoff (STAR), the smallest worst defeats for Condorcet methods. A method put together from several, such as those found by the search, has no count of its own: the highest mean scores.
  - **Strategic shares:** what the percents of these sliders are.
    - **Fixed %:** the shares, the same in every election.
    - **Random by election** (the default): the means of shares that are Beta distributed between elections. The slider next to it is their standard deviation (of a mean of 30 %; less near 0 and 100 %), by default 15 points: 30 % ± 15. The diagram mixes the colours of five equally likely elections, from few strategic voters to many: a pure colour wins in all of them. The errors are the means over the five. A drag shows one election, of the means.
  - **More strategic to the left:** the shares above are those at the centre; left of it more voters vote strategically, right of it fewer. 0 is the same share everywhere.
- **Voters:** Beta, or normal for the original Yee model.
- **Deviation:** $D$ from $0.05$ to $0.4$.
- **Hover** over the square to see the voters of that pixel: their 2D density over the square and their distribution along $x$ above it.

Or in Docker, without uv:

```sh
docker build -t yee-lab .
docker run -p 8000:8000 yee-lab
```

## Code

The code is the package `yeelab` in [src/yeelab/](src/yeelab/). There is one calculation path:

- `yeelab/margin/` computes only the shares each method needs, gives the winner with a margin that is 0 on every border, and traces the regions as polygons. Its methods are built from blocks in `yeelab/build/` (below).
- [docs/figures.py](docs/figures.py) uses the same regions for diagrams and exports them as PNG/SVG. The tests check the region geometry and its underlying shares against analytical and Monte Carlo references.

The voter distributions and ranking cells are defined in `ranking_cells.py` and `normal.py`; `voting.py` supplies shared IRV-round and Condorcet-cycle logic. `yeelab/web/` is the FastAPI app and page, on top of `margin/`.

`uv run pytest` runs the tests (GitHub Actions runs them on every push and pull request, and builds the Docker image); `uv run python docs/figures.py` regenerates the figures of [docs/math.pdf](docs/math.pdf) as PNG.
Yee diagrams in these figures are drawn from the margin-traced regions; the tests validate
shares against analytical and Monte Carlo references.

### Methods from blocks

[yeelab/build/](src/yeelab/build/) puts a voting method together from small blocks, like Scratch does, but with plain Python constructors:

```python
from yeelab.build import Tally, BordaCount, Plurality, Highest, Eliminate
from yeelab.build import Pairwise, Margins, StrongestPaths, Weakest, Unbeaten, Smith, Conditional

borda   = Highest(Tally(BordaCount()))
fptp    = Highest(Tally(Plurality()))
irv     = Eliminate(Tally(Plurality()), how="min")
baldwin = Eliminate(Tally(BordaCount()), how="min")
nanson  = Eliminate(Tally(BordaCount()), how="mean")

margins = Margins(Pairwise())
schulze = Unbeaten(StrongestPaths(margins))
condorcet = Unbeaten(margins)
minimax = Highest(Weakest(margins))
black   = Conditional(condorcet, when_true=condorcet, when_false=borda)
two_round = Unbeaten(margins, among=Highest(Tally(Plurality()), n=2))
smith_irv = Eliminate(Tally(Plurality()), how="min", among=Smith(margins))  # IRV within the Smith set

from yeelab.build import Score, ScoreComparisons

ballot  = Score(6, power=1.5)                   # scores 0 to 5 by the part of the way to the power 1.5
score   = Highest(Tally(ballot))
mj      = Highest(Tally(ballot, statistic="median"))  # majority judgment: the highest median score
star    = Unbeaten(ScoreComparisons(ballot), among=Highest(Tally(ballot), n=2))

# Conditions compare method results for each election; combine them with & or |
finalists = Conditional(
    (fptp == two_round) & (two_round != condorcet),
    when_true=score | condorcet,
    when_false=score | two_round,
)
star_finalists = Unbeaten(ScoreComparisons(ballot), among=finalists)

from yeelab.build import Top, Lead

# or a threshold: the highest total, or its lead over the second, from 0 to 1
Conditional(Top(Tally(Plurality())) > 0.55, when_true=fptp, when_false=two_round)
Conditional(Lead(Tally(BordaCount())) > 0.02, when_true=borda, when_false=schulze)

from yeelab.build import Bullet, Burial, Compromise, own_poll

Bullet(borda, share=0.3)                  # Borda where 30% of the voters bullet vote
Burial(borda, share=0.3)                  # Borda where 30% of the voters bury a frontrunner
Compromise(fptp, share=0.3)               # FPTP where 30% of the voters compromise on a frontrunner
Bullet(Burial(Compromise(borda, share=0.4), share=0.2), share=0.3)  
# 30% bullet vote; of the others 20% bury, 40% compromise
Burial(borda, share=0.3, only_if_pays=True)                 # only where it pays
Burial(borda, share=0.3, only_if_pays=True, answered=True)  # and the winner's voters cannot keep its win by burying back
Burial(borda, share=0.3, poll=own_poll(borda))              # the frontrunners by Borda scores, not first choices
Burial(borda, share=0.3, tilt=(-2, 0))    # 30% at the centre bury, more to the left, fewer to the right
```

A **ballot** gives each candidate points, [`Tally`](src/yeelab/build/blocks.py#L868) averages them over the voters of a pixel (with `statistic="median"`, it takes a score ballot's majority judgment instead), and a **winner** block ([`Highest`](src/yeelab/build/blocks.py#L1380), [`Eliminate`](src/yeelab/build/blocks.py#L1225), [`Unbeaten`](src/yeelab/build/blocks.py#L1428), [`Conditional`](src/yeelab/build/blocks.py#L1567)) picks the winner. **Condorcet methods** start from [`Pairwise()`](src/yeelab/build/blocks.py#L737); [`Smith`](src/yeelab/build/blocks.py#L1518) chooses the Smith set, the smallest set of candidates who each beat every candidate outside it, for another method to choose from. [`Top`](src/yeelab/build/blocks.py#L979) and [`Lead`](src/yeelab/build/blocks.py#L994) compare a tally, scaled to 0–1 for any ballot, with a threshold. [`Score`](src/yeelab/build/blocks.py#L403) ballots give scores from 0 to `levels - 1` by distance; `power` sets how sparingly the top scores are given. A block checks its input when it is built, and `repr` gives back the expression.

`method.evaluate(voters)` returns the **winner** and the **margin**. Each method computes only the shares it needs; the details are in [docs/math.pdf](docs/math.pdf).

## License

[MIT](LICENSE). The bundled [KaTeX](src/yeelab/web/ui/vendor/katex/LICENSE) and [uPlot](src/yeelab/web/ui/vendor/uplot/LICENSE) are MIT too.
