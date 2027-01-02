#set document(title: "yee-search")
#set page(paper: "a4", margin: 2.2cm, numbering: "1")
#set text(size: 10.5pt)
#set heading(numbering: "1.1.")
#show heading.where(level: 1): set text(size: 15pt)
#set math.equation(numbering: "(1)")
#set par(justify: true)
#show table: it => block(breakable: false, it)
#show raw.where(block: false): set text(size: 9pt)
#show raw.where(block: true): set text(size: 7.5pt)

#let data = json("data.json")
#let burial = json("burial.json")
#let distinct = json("distinct.json")
#let num(x, digits: 4) = {
  let s = str(calc.round(x, digits: digits))
  if not s.contains(".") { s += "." }
  s + "0" * (digits - s.split(".").at(1).len())
}
#let pct(x) = str(calc.round(100 * x)) + " %"
#let colours = (random: rgb("#3b6fb6"), hand: rgb("#d9822b"), ood: rgb("#3a9a5b"))

#align(center)[
  #text(size: 17pt, weight: "bold")[yee-search]
  #v(0.2em)
  #text(size: 11pt)[Searching for voting methods that resist burial: what is scored, on which
    configurations, and how the searches find methods]
]

#v(1em)

`search/` is a project of its own (its own `uv` lock and environment) that builds voting
methods out of the blocks of `yeelab.build` and looks for those that stay close to the
nearest candidate also when some of the voters bury or help a weak opponent.
@ch-methods describes the methods it can build, @ch-score how one method is scored,
@ch-sets the configurations of candidates it is scored on, @ch-fast how the scoring is made
fast, @ch-gp and @ch-conditional the two searches, @ch-select how the methods found are
chosen and checked, @ch-run how to run it all, and @ch-results the methods of the web UI's
row "Found by search".

= Methods as trees of blocks <ch-methods>

A method is a tree of blocks of `yeelab.build` (docs/math.pdf, chapter on the voting
methods): ballots (`Plurality`, `BordaCount`, `AntiPlurality`, `Score`), totals
(`Tally` of the mean, the median or the graduated median, `Weakest`), pairwise comparisons
(`Margins`, `ScoreComparisons`, `StrongestPaths`), methods (`Highest`, `Eliminate`, `Unbeaten`,
`DescendingCoalitions`), sets of candidates (`Highest(..., n=2)`, `Smith`, the union `|`
of two winners) and conditions (`A == B`, a measure `Top` or `Lead` against a threshold,
`&`, `|`) for `Conditional(condition, when_true, when_false)`.

The grammar (`grammar.py`) types every slot of a tree, so that only blocks that fit go
there: a *method* elects one candidate, *among* chooses candidates for another method to
choose from, *if* is the condition of a Conditional (a condition, or a method that is true
where it elects someone), a *measure* is `Top` or `Lead` of a tally of the mean, and so
on. The constants are few on purpose: the score ballots `Score(2)` and `Score(6)` with
power 1.5, the tie weights 0 and 1 of the score runoff, the thresholds 0.02, 0.05, 0.1,
0.2, 0.3, 0.4, 0.5, 0.55, 0.6 and 0.7, two or three finalists, and Smith sets of a
majority of 0.5, 0.55 or 0.6. D20 (two votes for the first two, `Highest(Tally(D21(...)))`)
is a method of its own, a leaf: weak alone, it may tell where others are right inside a
Conditional. `Undecided()` is left out: a method must try to elect someone everywhere. A
tree is at most 12 deep and has at most 60 nodes.

= Scoring a method <ch-score>

== The configuration and its diagram

A configuration is a set of candidates in the unit square and the deviation $d$ of the
Beta voters around every point (the voter model of YeeLab with the spread rule `rms`).
The method is run on the shares of the voters at every point of a grid of $G$ cells per
side, $(G+2)^2$ points with both walls: $G = 16$ for training, 24 for validation and 32 for
the test (@ch-select). Every point of the grid is drawn at the *geometric median* of its
voters, as the web UI starts ("Point in diagram is $p = arg min_q E||V - q||$"): the
winners are those of the voters of the grid, only placed elsewhere, and near the walls the
diagram leaves a strip empty (docs/math.pdf, the geometric diagram).

== Voters with powers of their own <sec-width>

A score ballot gives a candidate $t^p$ of the top score, rounded, $t$ the part of the way
from the farthest candidate to the closest. Real voters differ in $p$: those of Voter
Autrement 2017 and 2022 who filled two ballots have much the same $p$ on both. So every voter
has a $p$ of their own,
$ ln p tilde N(ln 1.5, w^2), $
wherever they are in the plane, with $w = 0.3$ unless told otherwise (`yee-search
--power-width`; 0 is one power for all, as in the runs of before 2026-12-29): two thirds of the
voters have a $p$ between 1.1 and 2.0.

Fitted to seven kinds of ballots as if the opinions behind them, from 0 to 100, were exact, $w$ is
0.40. That is too much: an error in a voter's lowest or highest opinion, the ends of the way,
moves all their other candidates alike, which looks like another $p$. Artificial voters who all
have one $p$, their opinions as inexact as the real ones, give a width of 0.05 to 0.28.
Corrected for that $w$ is 0.35 over the seven kinds (0.31 online, 0.44 in a representative
sample), and about 0.3 from the voters with two ballots. The lower is taken, as how each voter uses the
scale of the opinions is still in it.

Each of the 64 points that sample a rectangle of the voter grid takes another quantile of
$p$, which is within 0.00002 of 151 kinds of voters in the mean error of a method.

== Burial and pushovers <sec-burial>

A burying voter ranks the one of two frontrunners they like less last and gives it 0 on a
score ballot (the web UI's "Burying voters"). No one knows how voters would bury: against
whom, whether also where that does not pay, and whether the other side answers. A method
searched for against one such model may be good against that one only, so a method is scored
in five *scenarios*, one with every voter sincere and four with a share $b$ of the voters voting tactically:

- _both, first choices_: a stress test. The share $b$ of the voters of both camps bury at every
  point, also where that elects a third candidate they like less. The frontrunners are the
  two with the most first choices, `Burial`'s default poll: the web UI's burial as it starts.
- _both, mean score_: the same against the two with the highest mean scores (`SCORE_POLL`).
- _answered_: the share $b$ of the camp of the frontrunner who loses bury the winner, or help a weak third
  candidate too, a *pushover*, only where that makes theirs win and where the camp of the winner cannot
  keep its win by an answer (`Burial(..., only_if_pays=True, answered=True, pushover=...)`). The
  frontrunners are the two with the highest mean scores.
- _unanswered_: the same where the camp of the winner does not answer. It is reported only, and not in $J$.

A camp helps the third candidate to take the winner's place in a runoff or a second round that theirs then wins. So its
pushover is, of those whom theirs beats head to head, the one with the highest mean score, which needs the least help
(`strategic.pushed`): one for a camp and a point, whatever the method. Those who help it give it the top score and the
winner 0; on a ranking it goes directly below their first choice, whom they would rather see win, and the winner last.
The camp of the winner answers a burial by burying back, or by burying the pushover as well, and the help by burying
both, the pushover directly above the other frontrunner, also if it is their first choice. That is far from all they
could do. With every other candidate raised or buried or neither, by both camps, whichever pays and whichever answer
holds, 19 methods err by 0.0003 more or less on average in this scenario, and by 0.0014 at most (`borda`), on 228
configurations that the rule was not picked on. Until 2027-01-01 the camps could only bury.

How many would bury is not known either, and it differs between elections. So $b$ is random, one
number for an election (which of its voters bury is random already, unlike $p$, which each has of
their own):
$ b tilde "Beta"(2.5, 5.8), $
of the mean 0.3 and the standard deviation 0.15 (`evaluate.BURYING`): between 15 and 45 % in two
thirds of the elections, over half in one of nine. The mean is a judgement, not an estimate. The error
in a scenario is its mean over $b$, taken as that at 18 % and 49 % weighing 0.62 and 0.38
(Gauss--Jacobi quadrature, exact where the error is a cubic in $b$): on 229 new configurations this
gives the $J$ of the best methods within 0.0002 of the whole distribution's. The errors grow faster
than $b$, so elections with much burial count for more than their number. Until 2026-12-30 $b$ was
0.3 in every election.

The frontrunners do not depend on the method, so all are scored at the same points against
the same candidates. The two highest mean scores are nearly those that a method's own count
names: on 147 configurations of no set, the known methods come in nearly the same order by
the answered burial, without pushovers, with either (Spearman's $rho = 0.98$; with the two with the most first
choices, $0.66$). FPTP and the two-round system cannot be moved by the first burial, which
changes neither the first choices nor the head-to-head of the two frontrunners, nor by a pushover helped.

Until 2026-12-28 the first of the three was the only one. What does best against it need not
do so against the others: `search_5` and `search_6`, the first two of @ch-results by it, are
behind `search_1`, `search_2` and `search_7` by the second, and `search_8`, the third by it,
is behind STAR there.

== The error <sec-error>

At a point $x$ that elects the candidate $w$ the loss is
$ ell(x, w) = r / (r + s), quad r = ||x - w|| - min_c ||x - c||, $
$s$ the median distance between two candidates: 0 where the nearest candidate wins, close
to 1 far from it. A point without a winner (a cycle, a draw) counts as won by the farthest
candidate, so that a method cannot leave out the points it decides badly. The error of the
method over an area $A$ is relative to a candidate drawn at random at every point,
$ e_A = (sum_(x in A) a_x ell(x, w_x)) / (sum_(x in A) a_x 1/C sum_c ell(x, c)), $
$a_x$ what the point weighs. $A$ is the region around the candidates $F$ (the
dashed outline of the web UI's "metrics region") and those places beyond it that make the error the largest:
$ e = max_(A supset.eq F) e_A, quad a_x = "area"(x) dot e^(-d(x) \/ D), $
$d(x)$ the distance of $x$ from $F$ and $D$ the deviation of the voters. So an error counts wherever it is, in as
many pieces as there are, and what the method does right far away does not hide it, but it counts the less
the farther away it is: 37 % one deviation from $F$, 5 % three, as elections far from every candidate are rare.
The best $A$ is $F$ and the points beyond it whose own $ell$ over that of a random winner is above
$e$, found in a few rounds (`metrics.extended`). Until 2026-12-31 the error was
$0.8 e_F + 0.2 e_"whole diagram"$. For configuration $k$, $e_k^s$ is this error in the scenario $s$, the mean over $b$.

The web UI shows $sqrt(e)$, the search does not take the root: of two methods, one that errs by 20 % in the web
UI in every election and one by 0 in half of them and by 40 % in the others, the mean of the roots would make no difference,
while $J$ is twice as large for the second.

== The objective

$ J = op("trimmed mean", limits: #true)_k lr((1/8 e_k^"both, first" + 1/8 e_k^"both, score" + 3/4 e_k^"answered")) + 0.00015 dot "complexity", $
lower being better: a quarter the stress test, in which voters bury also where it harms them, and the rest the
tactic that pays (`evaluate.WEIGHTS`; half and half until 2026-12-31, and burial alone until 2027-01-01).
Sincere voters have no weight of their own, as elections where hardly anyone buries are in the
distribution of $b$; until 2026-12-30 a third of $J$ was theirs. A method that only resists burial
is FPTP, whose error is large without it. The trimmed mean leaves out, for each method, the 5 % of the configurations
it does best on and the 5 % it does worst on ($floor(0.05 K)$ of each end of $K$
configurations), so that a few configurations do not decide the order; the errors of the
scenarios reported with $J$ (_both_ the mean of the two polls) are the means over the same
kept configurations. A method that fails or takes too long has $J = infinity$.

== Complexity <sec-complexity>

The complexity is how long it takes to describe a method, so that of two methods that err
alike the simpler one wins. Kolmogorov called the complexity of a thing the length of the
shortest program that makes it. That length cannot be computed and depends on the language;
`complexity.py` measures the length of one description, in the language of the blocks of
`yeelab.build`, in _operations_:
$ "complexity"(m) = 1/11 (6 dot "words"(m) + sum_(b in B(m)) "operations"(b)), $ <eq-complexity>
where $B(m)$ is the set of the kinds of block that $m$ uses, each once, and a _word_, a block
written in the method, counts as 6 operations. The 11 keeps the methods the search finds
where they were before 2026-12-28, when every block counted the same. The cost in $J$ is
$0.00015$ times the complexity ($0.0001$ until 2026-12-31, when the errors were smaller).

*What is inside the blocks.* `definitions.py` writes every block the shortest plain way, all
in one style, and counts the calls, comparisons, sums, lookups, loops and choices of it, not
the names and numbers. The tests check that these definitions elect whom the blocks do. A
method pays for a definition once, however often it uses the block:

#figure(table(columns: 6, align: (left, right, left, right, left, right),
  ..data.operations.map(((name, n)) => (raw(name), [#n])).flatten()),
  caption: [The operations inside the blocks (`definitions.OPERATIONS`).])

So DAC, one block, is not simpler than FPTP, whose three are short: what is hidden in a block
is paid for too. `Unbeaten` and `Dominance` have no definition of their own but those of minimax,
`weakest` and `highest`: the Condorcet winner is the candidate who does best in their worst
comparison, where that one is won, and minimax elects the same one there. So the two cost the
same, alone and as a finalist; the check that the comparison is won is left out.

*What is written.* The words of a method are

- *one for every distinct block*: two blocks are the same if they have the same type,
  parameters and children (the same `repr`). A method in a condition and in a branch, or the
  score ballot that four blocks read, is written once, as `methods.py` writes it once by name.
  `Tally`, `Weakest` and `Union` are free: without them no ballot or comparison gives a
  winner. Parameters (`n=2`, `how="mean"`, a threshold) are free too;
- *one for each change of a repeated part*: a part that is another one of the method with
  something in it changed (a number, a method) costs one word for every thing that changes,
  however often it occurs in the part, and what is written anew. A chain of the same step for
  `Coarse` of 2, 3 and 6 groups is one step and what changes in it, not three steps; a
  chain of three different steps is paid for in full;
- *two for a Conditional around another*: a chain of three, each in the else-branch of the
  one before, has Conditionals 0, 1 and 2 deep and pays $2(0 + 1 + 2) = 6$. A step that repeats another with a change neither pays it nor counts as one around others: a
  repeated step is a list, not a nest;
- *one for every `among=`, each time it occurs*, not once: with distinct blocks alone a part
  copied into another `among=` was nearly free, and the genetic programming grew chains of
  `among=` that repeat the same finalists.

*A second vote* (`SecondRound`, @sec-second) costs 10 more, once a method: the length of the description does not
see that everyone has to come to the polls twice. The number is a choice, about what all of `search_11` costs.

*Examples.* STAR, `Unbeaten(ScoreComparisons(Score(6)), among=Highest(Tally(Score(6)), n=2))`,
writes `Unbeaten`, `ScoreComparisons`, `Score(6)` (read twice, written once) and `Highest`, and
its `among=` makes #data.complexity.star.words words; inside its blocks are
#data.complexity.star.operations operations, so its complexity is
$(6 dot #data.complexity.star.words + #data.complexity.star.operations) \/ 11 = #num(data.complexity.star.complexity, digits: 1)$.
The steps of @tab-complexity are "where the score of `Coarse` of so many groups and the
comparisons of the scores elect the same, it wins, else the next step", with 6, 3 and 2
groups: each step after the first adds only about
#calc.round(data.complexity.at("3 steps").complexity - data.complexity.at("2 steps").complexity, digits: 1).

#figure(table(columns: 6, align: (left, right, right, right, right, right),
  [method], [blocks], [distinct], [words], [operations], [complexity],
  ..for (name, c) in data.complexity {
    (if "step" in name { name } else { raw(name) }, [#c.blocks], [#c.distinct], [#c.words], [#c.operations],
     [#num(c.complexity, digits: 1)]) }),
  caption: [Blocks, distinct blocks, the words and operations of the description and the
    complexity of some methods of `methods.py` and of chains of one repeated step. `adhoc` is
    a chain of 110 words in full that repeats its steps.]) <tab-complexity>

= The configurations <ch-sets>

== Random configurations and hand-made families

A random configuration has 3, 4, 5 or 6 candidates drawn uniformly in $[0.1, 0.9]^2$, each
two at least 0.08 apart, and a deviation of 0.1, 0.2 or 0.3. The hand-made families are the
hard cases: _dark horse_ (two frontrunners close to the centre and a weak third far away,
who can win where the voters of each frontrunner bury the other), _dark horse four_ (one
more candidate on the other side), _center squeeze_ (a Condorcet winner at the centre with
few first choices, three around it), _clones_ (two nearly equal candidates and two others),
_collinear_ (candidates on a line), _near walls_ (candidates at the walls and corners),
_triangle_ (an equilateral triangle, where burial easily makes a cycle) and _outlier_ (three
close together, one far away). A family is a function of its parameters, so that the sets
hold other instances of it: turned about the centre, spread wider or narrower, with other
voters.

== The sets

#figure(table(columns: 4, align: (left, left, center, right),
  [set], [made of], [grid], [configurations],
  [train], [12 random (seed 1); the families at 0°, scale 1, deviation 0.2; two of the web UI], [16], [#data.sets.train.len()],
  [wide], [train but the two of the web UI; 36 random (seed 6); the families at 200°, scale 1.05, deviation 0.12], [16], [#data.sets.wide.len()],
  [validation], [20 random (seed 2); the families at 90°, scale 0.9, deviation 0.15], [24], [#data.sets.validation.len()],
  [test], [200 random (seed 3); the families at 30°, 135° and 250° (scales 1.1, 0.8, 1, deviations 0.1, 0.25, 0.3);
    out of the training distribution: 20 of 7 or 8 candidates (seed 4), 20 of deviation 0.05 or 0.4 (seed 5)],
    [32], [#data.sets.test.len()]),
  caption: [The sets of configurations, which share none. GP trains on `train`, the search of
    Conditionals on `wide`.])

The two configurations of the web UI in `train` are its Setup 2 and Setup 3
(`configs.web_configs`, deviation 0.2): four candidates nearly on a diagonal, the two in the
middle close together, and three candidates around a fourth. They count as any other.

A configuration is left out of every set where a candidate is nearer than 0.1 to a wall, or
nearer than 0.05 to the strip the geometric diagram leaves empty along the walls: such a
candidate is drawn at the very edge of the web UI's diagram or beyond it. The strip is
wider for wider voters:

#figure(table(columns: data.strip.len() + 1,
  [deviation], ..data.strip.keys().map(k => [#k]),
  [empty strip], ..data.strip.values().map(v => [#v])),
  caption: [How far from a wall, at most, the geometric diagram starts.])

The rule leaves out #data.dropped.train.len() configurations of the training set,
#data.dropped.wide.len() of `wide`, #data.dropped.validation.len() of the validation set and
#data.dropped.test.len() of the test set: every instance of _near walls_, two of _outlier_ in
the test, and random ones with a candidate near a wall and wide voters.

#let config-box(c, side: 1.08cm) = box(width: side, height: side, stroke: 0.4pt + luma(170), clip: true, {
  for p in c.candidates {
    place(dx: p.at(0) * side - 1.3pt, dy: (1 - p.at(1)) * side - 1.3pt,
      circle(radius: 1.3pt, fill: colours.at(c.kind)))
  }
  place(bottom + right, dx: -1pt, dy: -0.5pt, text(4.5pt, fill: luma(110))[#c.deviation])
})
#let set-figure(name) = figure(
  grid(columns: 14, gutter: 2pt, ..data.sets.at(name).map(c => config-box(c))),
  caption: [The #name set: the candidates of every configuration in the unit square and its
    deviation; random #box(circle(radius: 2pt, fill: colours.random)), hand-made
    #box(circle(radius: 2pt, fill: colours.hand)), out of the training distribution
    #box(circle(radius: 2pt, fill: colours.ood)).])

#set-figure("train")
#set-figure("validation")
#set-figure("wide")
#set-figure("test")

= Making the scoring fast <ch-fast>

Scoring a method runs its blocks on the voters of every configuration, sincerely and in each
of the burials at every pair of frontrunners (about five a configuration). On a grid of 324
points that is hundreds of small numpy calls for every configuration, where the calls cost
more than the arithmetic. What the search does about it:

- What a method elects in the scenarios of @sec-burial follows from what it elects where the
  voters vote in one of eleven ways, the *states* (`evaluate.STATES`), at each of the two $b$: sincerely; both camps
  burying, against the frontrunners of either poll; and, against the two with the highest mean scores, either
  camp burying alone, burying where the other one buries its pushover too, helping its pushover alone, and helping
  it where the other one buries both. Where a frontrunner wins sincerely, the other one wins instead if it does with
  its camp alone, unless the first one still wins with one of the answers (`evaluate.elected`). The
  tests check the winners against `Burial` run on the voters.
- The shares of the voters every method of the grammar can read are computed once for every
  configuration and kept (`Prepared`), and so are those of the voters in each state
  (`Prepared.rows`): they do not depend on the method. The tables of all score ballots of a
  configuration are kept while it is prepared, so each is built once, and forgotten then.
- The configurations with the same number of candidates are one row of points (`Batch`),
  their voters in all eleven states at both $b$ one after another. A method decides each point on its own,
  so it is evaluated once on each row, 4 calls for the 20 training configurations instead of
  about 420, and elects at every point what it elects on the configuration alone. The
  rankings of a row are those of all its configurations, each configuration's voters having
  none of the others'.
- What every subtree that elects or chooses candidates gives is remembered for each row
  (`Memo`, 256 MB a process, the least recently used going first): a child of the genetic
  programming keeps most of its parent, an enumeration most of the smaller methods. A block
  runs its children on the voters it got, so a subtree gives the same wherever it is.
- The maps of the library of @ch-conditional and the report score one configuration at a
  time, a `Batch` of its own.

With the one burial of before 2026-12-28, 300 consecutive methods of a genetic programming
run took about 50--70 ms each instead of 150 ms; the five states of before 2027-01-01 took about a fifth more, and the
eleven take two and a half times as long as those, eliminations on the rankings up to five times.
What is left is mostly arithmetic (majority judgment, the pairwise blocks).

- The compiled kernels run in the worker's own thread, not handed to a thread pool chunk by
  chunk.
- The workers (4 by default, a process each) score methods in parallel, each with a time
  limit (60 s).

= Genetic programming <ch-gp>

`yee-search gp` evolves a population of 1000 trees of the grammar. The first population is
the methods of `yeelab.build.methods` the grammar can build, the best of a search of
Conditionals where given (`--seed-from`, 20 of each of its rankings) and random trees of
depth 3 to 8. Each generation keeps the 5 best, adds 25 % of new random trees, and fills the
rest with children of parents chosen by tournaments of 5: a crossover swaps subtrees of the
same type (half of the children), a mutation regrows a subtree, redraws one node or hoists a
subtree into the place of its ancestor. Of the methods that err alike on every
configuration only the best stays, and where the best has not improved for 30 generations
the whole population starts again from random trees. The 50 best methods of the training
(the hall of fame) are scored on the validation set after every generation. A run writes
every method scored (`evals.jsonl`), so that a run stopped (by a power cut: `resume.sh`)
goes on without scoring any method twice.

= The search of Conditionals <ch-conditional>

`yee-search conditional` scores every Conditional of two methods of a library, and of two
conditions and three methods, without running a block for any of them.

== The library and its maps

The library is every method of the grammar of at most 8 blocks (enumerated, not drawn), the
methods of `yeelab.build.methods` the grammar can build and the best of the GP runs. For each
one and each configuration its *map* is kept: the winner at every point in each of the eleven
states of the voters at both $b$ (@ch-fast; `maps/`, shared by every run). Methods with the same maps
everywhere are one: of 11340 methods 1234 differ on `wide` (in the five states of before 2027-01-01, 1092 of 11337).

== Why the maps are enough

The states are pointwise: a poll names the frontrunners at a point among the sincere voters,
and the pushovers, whatever the method, and the method then runs on the voters of the point as they vote. So a
Conditional elects in a state $s$ where its condition is true in it what its first branch
elects in it, else what its second does,
$ "Conditional"(c, A, B)_s = "where"(c_s, A_s, B_s), $
and a condition $X == Y$ is where the maps of $X$ and $Y$ agree. The maps of the library give
the maps of every Conditional of it, and those its winners in the scenarios; the tests check
them against the blocks run.

== Every Conditional at once

The loss of a point depends only on its winner, so with $l_X$ the losses of method $X$ at
every point (of every configuration in every state, weighted as in $J$),
$ J("Conditional"(c, A, B)) = c dot l_A + (1 - c) dot l_B + "cost", $
a part of $A$ alone and a part of $B$ alone. For a condition, the best two methods are the
best $A$ of the first part and the best $B$ of the second, and the products $c dot l_X$ of
all conditions with all methods are one matrix product: about $2.6 dot 10^12$ Conditionals,
under half a nanosecond each on 4 cores. The conditions are where a method
elects someone, `Top` or `Lead` of a tally against every threshold, $X == Y$ of every two
methods of the library (about 490 000 that differ), and `&` of two of the best of those, each
maybe negated: with $A$ and $B$ swapped, every `&` and `|`.

That is exact but for the answered tactics. Whether one pays depends on whom the whole
Conditional elects with it and without it, which is not a part of $A$ alone and a part of
$B$ alone. The products count what a tactic makes worse for a branch, where it pays, if the
condition takes that branch at the votes of the camp that buries, or helps its pushover, alone, and everything else
of it if the condition does so at the sincere votes (`Search.losses`): exact wherever the tactics
do not change the condition.

Two levels separate as well:
$ J("Conditional"(c_1, A_1, "Conditional"(c_2, A_2, B))) = & c_1 dot l_(A_1) + (not c_1 and c_2) dot l_(A_2) \
  & + (not c_1 and not c_2) dot l_B + "cost", $
three parts of one method each, so one matrix product a pair of conditions gives the best
three methods. Every two of about 2000 conditions are tried: the best of all, and the best
agreements $X == Y$ of FPTP, the two-round system and D20 with any other method.

== Finals of two methods <sec-finals>

In a final `Unbeaten(s, among=A | B)` the winners of two methods $A$ and $B$ meet in a
comparison $s$, as in `search_7`. Who beats whom does not depend on $A$ and $B$, so the maps of
the library and of the duel of every two candidates give the winners of a final in every state,
and its $J$ exactly. The comparisons are those of the scores of approval or of Score(6), the
voters who score both alike abstaining or deciding by their ranking, and those of the
rankings: with every two methods of the library 3.0 million finals, in a few minutes. In the coarse
vocabulary the finalists are two leaves (@ch-coarse); the library of the anchored one has
such finals already, and the plain one allows none.

== Exact scores

The matrix products sum over the points, which the error beyond the region around the candidates, the trimmed mean, the
complexity and the answered tactics do not. Which points beyond the region count depends on the error of the whole
method; the products take that of the median of the best tenth of the library for it (`Search.linear`, a step of
Newton's method). They leave out the 5 % easiest and hardest configurations for all methods alike (by the median error
of the library, as a method's best and worst configurations are mostly those), pay for a block that several parts have
once but not less for a part that repeats another with a change, and share the answered tactics out between the
branches. The best of them, by the products, are then scored exactly, ten times as many as are kept. They are ranked six
ways: by $J$, without the cost of the complexity ("raw", to see whether a Conditional helps at all), the methods of the
library alone, two levels by $J$ and raw, and the finals.

= The plain vocabulary <ch-plain>

With `--plain` both searches use only methods that are simple to explain, each one a leaf: FPTP,
Two Round, the Condorcet winner, DAC, D20, MJ, graduated MJ, the trimmed means of the six scores and of Coarse(..., levels=3)
at a trim of 0, 5, ..., 45 or 49 (a trim of 0 is Score), and Coarse(..., levels=2), whose trim changes nothing:
of two scores the trimmed mean orders the candidates as the mean does. Only a Conditional joins
them, at most two inside each other (`grammar.PLAIN_NESTING`). Its condition is a comparison of two
methods, whether a method elects someone, Top or Lead of the first choices or of the mean score
against a threshold, or those combined. The Condorcet winner elects no one in a cycle, so it needs
such a Conditional around it, a cycle being as bad as always.

= The coarse vocabulary <ch-coarse>

With `--coarse` both searches use the six scores counted in fewer groups, `Coarse(..., levels=n)`
for $n$ = 2, 3 or 6 (6 being the six scores themselves), and the methods burial moves little.
The leaves are FPTP, Two Round, the Condorcet winner, the mean of Coarse 2 and the trimmed means
of Coarse 3 and 6 at a trim of 0, 5, ..., 45 or 49; with `--extra` D20, DAC and KOTH too. A
runoff (`coarse_runoff`) is the Condorcet winner of the score comparisons of a coarse ballot,
equal scores abstaining or ranked (tie weight 0 or 1), among the candidates who draw at the top
of a trimmed mean (`Drawn`), the two or three best of one, or the winners of two leaves. The
ballot of the runoff need not be that of the trim: Coarse 2 at a trim of 20 % draws the
candidates fewer than a fifth of the voters disapprove of, and Coarse 6 decides among them. A
runoff is never among the candidates of another, nor a Conditional.

Conditionals join them, at most two inside each other, as in @ch-plain, but a _chain_ that
repeats one step is as deep as one of them, however long: "where FPTP elects whom $X_1$
does, $X_1$, else where it elects whom $X_2$ does, $X_2$, else ...". A step is the condition and
what is elected there, and each one must be another step around it with one change: one method
in the place of another, or one number (the groups of `Coarse`, a trim), wherever it occurs
in the step (`grammar.one_change`). The complexity charges such a step only for its changes
(@sec-complexity). A condition compares two
methods, asks whether one elects someone, or is `has_winner`: some trim of Coarse 3 or 6 elects
the winner of a method (`CoarseTrim(...).has_winner(method)`, computed exactly over all trims,
a microsecond or a few a point); and those combined by & and |, `has_winner` never negated
inside them, as no block negates it. So `Conditional(has_winner(3, two_round), two_round, X)`
keeps the two-round winner where a trimmed mean of the three groups agrees with it. Top and Lead
are not in it. The search of Conditionals takes these leaves and the runoffs among a draw or the
best of a trimmed mean as its library (those among two leaves are its finals,
@sec-finals), and `has_winner` of each leaf as conditions, from maps of their own that are no
primitives (`primitives.Holds`).

The search of Conditionals has a stage of its own for the chains (`conditional.Chains`). A
_family_ is all the steps one change apart: a step with one of its methods left open, for
every method of the library, or with every number of groups or every trim. The families are
those of the agreements "$F == X$, then $X$" of all the methods and those of the steps of the best
Conditionals. In each family the 12 best first steps are taken, and the chains grown by
the steps that lower $J$ the most before the method elected at last, which is then chosen
again, again keeping the 12 best, up to 8 steps. The best of them, of two steps or more, are
ranked apart ("chains"). In the genetic programming one more operator repeats a step of a
method with one of its methods changed.

The genetic programming remembers conditions as it remembers
methods (`evaluate.Memo`), so a child that keeps its parent's `has_winner` does not compute it
again.

= The anchored vocabulary <ch-anchored>

With `--anchored` both searches join two kinds of methods: scored ones, which a burying
voter moves, and anchors, which burial moves little or not at all.

*Scored methods* are all on the ballot Score(6), as the highest of some totals: the mean, the
trimmed mean at 5, ..., 45 or 49 (both ends), the low-trimmed mean at 10, ..., 70 (only the
voters who give the least are taken off, `Tally(..., side="low")`), the judgment at the
quantile 0.4 or the median (majority judgment, `Tally(..., statistic="median",
quantile=q)`), and the graduated one (`Tally(..., statistic="graduated")`).

*Anchors* are FPTP, Two Round, D20, IRV, the three-round system, and the Condorcet winner
resistant to a margin $m$ = 0.03, 0.05 or 0.08 (`Conditional(Dominance(Margins(Pairwise()))
> m, Unbeaten(...), irv)`: the Condorcet winner where it wins every duel by more than $m$
of the voters, else IRV).

Three kinds of block join them:

- a Conditional, at most two inside each other, with the conditions of @ch-plain and
  Dominance of the pairwise margins or of the score comparisons against a threshold;
- a runoff on the scores of each ballot (`score_runoff`, tie weight 0 or 1) among the two
  or three best of the first choices or of any scored totals, or the winners of two leaves
  (STAR is the runoff among the two best by the mean);
- a scored method only among the finalists of the first choices (`highest_among`), as
  the highest trimmed mean of the two with the most first choices.

A union is only of two leaves, a Conditional being no finalist. The anchors and the scored
totals read shares the voters already have for every method (@ch-fast), so the vocabulary
needs nothing new. The search of Conditionals (`conditional --anchored`) takes as its
library the methods of this vocabulary without a Conditional (`grammar.anchored_library`,
about 1560), and reads Top and Lead of the first choices and of the mean score as measures;
Dominance as a condition is only in the genetic programming, the maps of the
library holding no more measures than those.

= Choosing the methods <ch-select>

Of millions of methods, the best on a few configurations is partly chance. So the best 200
of each ranking on the training set are scored on the validation set, the best 20 of those
on the test set, and only the test set, of other configurations and a finer grid, tells how
good a method is. The test set has been used to choose the methods of the web UI's rows,
which makes their test scores somewhat too good; a new set of the same kind, used once, tells
how much. Two methods are best compared configuration by configuration: the table of
@ch-results gives on how many test configurations a method errs less than Star Two Round
and on how many more, by the error that $J$ is the mean of.

= Running it <ch-run>

```sh
cd search
uv run yee-search conditional --out runs/cond --maps runs/2026-10-27-conditional/maps
uv run yee-search gp --out runs/night --until 06:00 --seed-from runs/cond
uv run yee-search report runs/night        # its best and the known methods on the test set
./night.sh 06:00 4                         # all three, until 06:00, with 4 workers
./night.sh 06:00 4 plain                   # the same over the plain vocabulary (@ch-plain)
./night.sh 06:00 4 coarse                  # the coarse vocabulary (@ch-coarse); coarse-extra with D20, DAC, KOTH
```

A run of the search of Conditionals writes `library.json`, `train.json`,
`validation.json`, `test.json` and `summary.md` (the table of @ch-results); a GP run
`evals.jsonl`, `validation.jsonl`, `generations.jsonl`, `hall.json` and the report.
`night.sh` keeps the computer from sleeping while it runs, but not with the lid closed in
KDE. Each GP worker holds about 1.2 GB of voters and remembered subtrees. A run is
not continued where its methods were scored in other scenarios, with another complexity
(before 2026-12-28) or with voters of other powers (@sec-width): its $J$ does not compare with
that of the methods it would add.

= The methods found <ch-results>

A full search by the present $J$, which has pushovers (@sec-burial) and the cost of a second vote (@sec-complexity)
since 2027-01-01, found nothing better (@sec-present). The first table, @sec-second and @sec-present are by it;
@sec-free, @fig-share and @tab-share by the one before, where the camps only bury; and the other numbers in the text
by that until 2026-12-31 (@sec-error).

The first searches had $b = 0.3$ in every election and a third of $J$ for sincere voters (@sec-burial), as
the numbers in the text down to @sec-share do; the table has the random share. The full one was run with powers of the widths 0.3 and 0.4 (@sec-width), and both times
the same method is the best on the test set, `search_9`: `minimax_score` where Borda among its
three best agrees, else the majority judgment among its two best. On 229 new configurations it
does not keep that lead. Over both sets, at the width 0.3, its $J$ is 0.00964, that of
`minimax_score`, much the simplest, 0.00956, and that of `search_7_3` 0.00967 (0.00970, 0.00969
and 0.00983 at 0.4): a tie, the 95 % interval of every difference between them holding 0.
`search_10`, the majority judgment where the same Borda winner agrees, else `minimax_score`, is
level with them (0.00956 and 0.00968), but was picked with the new configurations in sight.
`star` is 0.0029 to 0.0030 behind (0.0027 to 0.0029 at 0.4).

`minimax_score` is that good because equal scores abstain. Minimax on the rankings, which it is where
the ranking counts at equal scores (`tie_weight=1`), errs as little with sincere voters (0.0061
against 0.0064), but twice as much where both camps bury against the two highest mean scores (0.0331 against 0.0159): a
voter who buries gives a frontrunner 0, and the candidates that they gave 0 anyway gain nothing
by it, where on a ranking all of them do.

With one power for every voter the search finds `search_7_3` by itself, among 3.0 million finals
(@sec-finals), and nothing better, but its lead is a tie too: 0.00965 over both sets, against 0.00986 of
`minimax_score`. The powers of their own help the judgments by the median the most: at the
width 0.3 the $J$ of `mj` is 0.0215 instead of 0.0237 and that of `gmj` 0.0193 instead of 0.0208.

#let shown = data.scores.pairs().sorted(key: p => p.at(1).J)
#show table.cell.where(y: 0): set par(justify: false)
#figure(table(columns: (auto,) + (1fr,) * 5 + (1.2fr, 1.5fr, 1.1fr), inset: (x: 5pt, y: 3.8pt), align: (left, right, right, right, right, right, right, right, right),
  [method], [$J$], [$J$ without cost], [sincere], [both, first choices], [both, mean score], [answered],
  [better / worse than STR], [com\-plexity],
  ..for (name, s) in shown {
    (raw(name), [#num(s.J)], [#num(s.raw)], [#num(s.sincere)], [#num(s.both_first)], [#num(s.both_score)],
     [#num(s.answered)], [#pct(s.better) / #pct(s.worse)], [#num(s.size, digits: 1)])
  }),
  caption: [The methods of the web UI's rows on the test set (230 configurations, grid 32), the
    voters' powers of the width 0.3 (@sec-width), a random share of them burying: the
    errors in the scenarios (@sec-burial) are the means over the configurations $J$ keeps.])

Three of them, as `yeelab.build.methods` writes them (`nanson`, `d20`, `mj`, `M` and
`score_ballot` are its names):

```python
search_5 = Conditional(
    nanson == Highest(Tally(score_ballot), among=Highest(Tally(Plurality()), n=2)),
    when_true=nanson,
    when_false=Conditional(Unbeaten(ScoreComparisons(score_ballot)) == d20,
        when_true=d20,
        when_false=Highest(Tally(score_ballot, statistic="median"), among=Highest(Weakest(M), n=2))))
search_6 = Conditional(
    Highest(Tally(score_ballot), among=Highest(Tally(Plurality()), n=2)) == nanson,
    when_true=nanson,
    when_false=Unbeaten(ScoreComparisons(score_ballot),
        among=Highest(Tally(score_ballot, statistic="median"),
                      among=Highest(Tally(score_ballot), n=2)) | d20))
search_7 = Unbeaten(ScoreComparisons(score_ballot, tie_weight=1.0),
                    among=mj | Unbeaten(ScoreComparisons(score_ballot)))
```

`search_6`: Nanson's winner where the higher mean score of the two with the most first
choices agrees with it, else a runoff on the scores of each ballot between the higher
median score of the two best by mean score and D20's winner. `search_7`: the runoff of
`search_1` between the majority judgment and the Condorcet winner of the score comparisons,
counting each ballot's ranking where its scores tie.

`search_7_1`, `search_7_2` and `search_7_3` were put together by hand, before the search had
finals: `search_7` with other finalists. The first takes `minimax_score` for the Condorcet winner of the score
comparisons, which it elects where there is one, and someone in a cycle too; the second the
graduated majority judgment (`gmj`) for the majority judgment; the third both.

== Without the cost of the complexity <sec-free>

On 2026-12-31 the search of Conditionals and finals ran with no cost of the complexity, up to 100, in rounds: the best of
one were the parts of the next. It trained on 120 configurations; those below it never saw. The best is
of the complexity 89, further rounds only fitted the training better. `search_12` is what is left of it
when all parts that bring little on the training are cut off, of the complexity 38.7:

```python
search_12 = Conditional(
    Top(Tally(approval_ballot)) > 0.5,
    when_true=Conditional(
        (Eliminate(Tally(Plurality()), how="mean") == search_9)
        & (Unbeaten(ScoreComparisons(approval_ballot), against=d20, order=Tally(Plurality()))
           == Unbeaten(ScoreComparisons(approval_ballot, tie_weight=1.0), among=dac | borda)),
        when_true=approved,
        when_false=search_9),
    when_false=search_11)
```

`approved` is the candidate the most voters approve or, if others beat it head-to-head, the best of
those by `gmj`. Alone it errs much where both camps bury; where simple methods agree, on some 70 % of the
points around the candidates, it errs less than `search_9`. Elsewhere `search_9` decides, and `search_11` where no one has the approval of a majority.

Without the cost its $J$ is 0.0151 on the test set and 0.0137 on 228 new configurations, against 0.0165 and 0.0142 of
`search_11`: 0.0009 less over both, the 95 % interval from 0.0002 to 0.0018. The method of 89 is 0.0015
ahead (0.0006 to 0.0025). With the cost both are behind `search_11`. The same idea at the complexity 16 is
not significantly better than `search_11` by $J$.

== With a second round of voting <sec-second>

`SecondRound` is the one block that does not count the same ballots again: the voters come a second time and rank two
finalists, sincerely, as between two no one gains by voting otherwise. So it takes two at most. `gmj_second_round` lets
the two best by `gmj` into it, `minimax_gmj_second_round` the winner of `minimax_score` and the best by `gmj` of all the
others (`Others`), picked out of 11 rules on 125 configurations and the test set. The search uses neither block;
@sec-present has the second rounds of its methods.

On the test set they have the lowest $J$ of the table, 0.0165 and 0.0162, with the 10 of their complexity for the
second vote. The fair comparison is that on 228 new configurations. There the second is, without the cost, 0.0009
ahead of the first (95 % interval 0.0005 to 0.0016), 0.0015 ahead of `search_11` (0.0001 to 0.0032) and 0.0008
ahead of `search_12` (from 0.0017 ahead to level). With the cost it is level with `search_11`, 0.0152 against 0.0151
(from 0.0016 ahead to 0.0014 behind), and the first has 0.0157. The one pushover charges `search_11` 0.0004 too much
where it is answered and the other two up to 0.0002 too little: with all the moves of @sec-burial the lead on it
without the cost is 0.0010, not certain (from 0.0026 ahead to 0.0003 behind), and with the cost `search_11` leads by
0.0006. So a second vote gains at most about what it is taken to cost.

Most of the gain is where both camps bury, an error of 0.014 on the test set against 0.021 of `search_11`; an answered
tactic leaves the two at 0.013 and 0.014, `search_10` at 0.011. What they do not withstand is a pushover that no one
answers: 0.035 for `gmj_second_round`, 0.026 for the other, whose first finalist is harder to keep out, against 0.017 of
`minimax_score` alone. The answer needs the voters whose first choice is the pushover too: if they do not bury it, the
answered error of the two rises by 0.002, and that of `search_11` and `minimax_score` by less than 0.0005 (125
configurations). Not in the model is that fewer voters may come the second time.

== The full search by the present $J$ <sec-present>

The full search of 2027-01-01, $4.2 dot 10^12$ Conditionals, the finals of all 760,761 pairs of methods in 5
comparisons and 3.9 million nested pairs of conditions, found at best $J = 0.0169$ on the test set: `search_10`
(0.0170) with `gmj` for `mj`. `search_11` has 0.0172. From the same maps the winners of every two methods, and that
of each with the best of the others by a count, were let into a `SecondRound`: `gmj` and Borda among its three best
come to 0.0157.

On the 228 new configurations of @sec-second, here on a grid of 24, which picked none of these finds,
`minimax_gmj_second_round` has 0.0148, `search_11` 0.0150, the second round of `gmj` and Borda 0.0153, the best find
without one 0.0156, `search_10` 0.0157, `minimax_score` 0.0159 and `search_12` 0.0188. All but the last are level
with `search_11` (the 95 % intervals hold 0), so no method was added. Whether it or `minimax_gmj_second_round` leads
depends on the cost of 10 for the second vote: without the cost they have 0.0136 and 0.0119.

== By the share of burying voters <sec-share>

@fig-share has the error of the best methods and of some known ones where 0 to 100 % of the voters bury, without
pushovers (the $J$ until 2027-01-01): the same share in every election, or a random one of that mean. @tab-share has all
at 40 % in every election. By $J$, up to 30 % in every election `search_10` and `search_9` lead, from 40 % `search_11`;
with a random share it leads from a mean of 30 %. Without the cost, as drawn, `search_12` leads at 30 and 40 % in every
election and at a random share of a mean from 10 to 40 %, `search_11` above. Only where everyone buries is the two-round
system ahead of it.

`search_11` is the best of a full search with 40 % burying in every election, one of its finals
(@sec-finals): a runoff on the scores between the winner of the graduated majority judgment and that of
`d20`, the candidate the most voters have among their two best. Almost all it gains is where both
camps bury. The test set picked it, but on the 229 new configurations too its $J$ at 40 % is 0.0129
against 0.0151 of `minimax_score`, and 0.0084 against 0.0073 at 20 %.

The full search with the random share of @sec-burial found none better. `search_11`, by then in its
library, came first on the test set again, $J = 0.0130$, before the best find, 0.0131: the same final
with the graduated majority judgment only among a wide Smith set of the score comparisons. The other
finds near it hold `search_11` or its two finalists too. On the test set and the new configurations
together it is ahead of `minimax_score` by $0.0013 plus.minus 0.0004$ and of `search_10` by
$0.0016 plus.minus 0.0004$ (the mean over all configurations and its standard error).

Burial does not move FPTP, and up to 40 % IRV, the two-round system, `gmj` and `mj` little, but their
errors are large without it. `minimax`, on the rankings, is among the best where no one buries
and loses the most by burial after `borda`.

#let line-colours = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647").map(rgb)
#let drawn = ("search_11", "minimax_score", "search_10", "star", "gmj", "score", "irv", "search_12")
#let error(rows, key) = if key == "J" { rows.J.zip(rows.size).map(((j, size)) => j - 0.00015 * size) } else { rows.at(key) }
#let share-plot(shares, key, title, high: 50, width: 6.9cm, height: 3.35cm) = {
  let y(v) = height * (1 - v / high)
  let grey = text.with(7pt, fill: luma(90))
  box(width: width + 0.9cm, height: height + 1.15cm, inset: (left: 0.8cm, top: 0.55cm), {
    place(dy: -0.55cm, text(8.5pt, title))
    for v in range(0, high + 1, step: 10) {
      place(line(start: (0pt, y(v)), end: (width, y(v)), stroke: 0.4pt + luma(if v == 0 { 130 } else { 220 })))
      place(dx: -0.8cm, dy: y(v) - 2.5pt, box(width: 0.7cm, align(right, grey[#v %])))
    }
    for share in (0, 0.2, 0.4, 0.6, 0.8, 1) {
      place(dx: share * width - 0.5cm, dy: height + 4pt, box(width: 1cm, align(center, grey(pct(share)))))
    }
    for (name, colour) in drawn.zip(line-colours).rev() {
      let e = error(burial.methods.at(name).at(if shares == "shares" { "fixed" } else { "random" }), key)
      let points = burial.at(shares).zip(e).map(((share, e)) => (share * width, y(100 * calc.sqrt(e))))
      place(curve(stroke: (paint: colour, thickness: if name == drawn.first() { 1.8pt } else { 1pt }, join: "round"),
        curve.move(points.first()), ..points.slice(1).map(point => curve.line(point))))
    }
  })
}
#figure({
  grid(columns: 2, column-gutter: 0.3cm, row-gutter: 0.1cm,
    share-plot("shares", "J", [The same share in every election]),
    share-plot("means", "J", [A random share between elections, by its mean]),
    share-plot("shares", "both", [The same share, both camps bury]),
    share-plot("shares", "answered", [The same share, answered burial]))
  for (name, colour) in drawn.zip(line-colours) {
    box(inset: (x: 4pt, y: 2pt), [#box(baseline: -2.5pt, line(length: 10pt, stroke: 1.8pt + colour)) #raw(name)])
  }
}, caption: [The error of the methods by the share of burying voters, on the test set: $sqrt(e)$, as in the web
  UI, without the cost of the complexity. Above both scenarios of $J$, below each alone (_both_ is the
  mean of the two polls). The random share has the spread of @sec-burial at the mean 30 %. By the $J$ until 2027-01-01,
  without pushovers.], kind: image) <fig-share>

#let at-40 = burial.shares.position(share => share == 0.4)
#figure(table(columns: (auto,) + (1fr,) * 5, align: (left,) + (right,) * 5,
  [method], [$J$], [sincere], [both], [answered], [complexity],
  ..for (name, s) in burial.methods.pairs().map(((name, s)) => (name, s.fixed)).sorted(key: p => p.at(1).J.at(at-40)) {
    (raw(name), ..("J", "sincere", "both", "answered").map(key => [#num(s.at(key).at(at-40))]),
     [#num(s.size.at(at-40), digits: 1)])
  }),
  caption: [The methods where 40 % of the voters bury, on the test set, by the $J$ until 2027-01-01, without
    pushovers.]) <tab-share>

== Telling everybody apart <sec-distinct>

Does a group of voters help itself where it alone gives every candidate a different score? Beside $J$, not in it, four
numbers say so of a method on `score_ballot`. A voter's _distinct_ ballot has different scores from 0 to 5, in the order of
distance, with the least sum of squares of their differences from the scores before rounding, so it takes 6 candidates at most.
At a point $x$ of the region around the candidates $F$ (@sec-error), $w_0$ wins where all vote as today and $w_c$ where the
supporters of $c$, those closest to it, mark the distinct ballot instead. Of these only the ones with equal scores today count,
$s_c$ of the voters, at the mean distance $d_c (e)$ from the candidate $e$:
$ g = (sum_x a_x sum_c s_c (d_c (w_0) - d_c (w_c))) / (sum_x a_x sum_c s_c (op("mean")_e d_c (e) - min_e d_c (e))), \
   S = 1000 op("trimmed mean", limits: #true)_k g_k, quad B = log_2 (sum_k h^+_k) / (sum_k h^-_k), $
$h^+$ and $h^-$ how often, weighed by $a_x s_c$, $w_c$ is closer to them than $w_0$ and farther. $B$ is of all configurations, not
trimmed, as in many no one is harmed. $S J$ and $B J$ are the same under the burial of $J$, the
frontrunners and pushovers those of today's ballots.

#figure(table(columns: (auto,) + (1.6cm,) * 4, align: (left,) + (right,) * 4,
  [method], [$S$], [$S J$], [$B$], [$B J$],
  ..for (name, s) in distinct.methods {
    (raw(name), ..("S", "SJ", "B", "BJ").map(key => [#num(s.at(key), digits: 2)]))
  }),
  caption: [Voters who tell everybody apart, on #distinct.configurations configurations of at most 6 candidates:
    #distinct.test of the test set and #(distinct.configurations - distinct.test) new ones, on a grid of 24.
    `yee-search distinct` measures every method on `score_ballot`,
    rankings and `d20` with one round of voting.]) <tab-distinct>

#let odds(name) = num(calc.pow(2, distinct.methods.at(name).BJ), digits: 1)
They say how much a method tempts voters to tell everybody apart, not how good it is: 0 is ideal. Under the burial of $J$, those
who do it gain #calc.round(calc.pow(2, distinct.methods.minimax_score.BJ)) times as often as they lose with `minimax_score`,
#odds("star") times with `star`, #odds("search_11") with `search_11` and #odds("gmj") with `gmj`; with `score` they lose
#num(calc.pow(2, -distinct.methods.score.BJ), digits: 1) times as often as they gain.
