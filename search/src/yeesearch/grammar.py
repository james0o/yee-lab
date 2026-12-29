"""A typed grammar of voting methods over the blocks of yeelab.build.

A method is a tree of Nodes, each one a Rule (a block's constructor with some of its
arguments fixed) with its constant parameters and its children. Every slot of a rule has a
type, and only the rules that fill that type go there, so every tree builds a block that
the constructors accept, nearly always (build() checks). The types:

    method   a Winner that elects one candidate (seats == 1)
    among    a Winner that chooses candidates for another one to choose among: a method,
             the n highest totals, the Smith set, the winners of two methods
    if       the condition of a Conditional: a Condition, or a method that is true where
             it elects someone (not in a cycle)
    condition  a Condition: two methods compared, a measure against a threshold, and those
             combined
    measure  Top or Lead of a Tally of the mean
    totals   CandidateTotals; tally a Tally (of the mean, the median or the graduated median);
             mean a Tally of the mean
    diffs    PairDiffs; cyclic those that can form a cycle (Smith and StrongestPaths need them)
    ballot   a Ballot; score a score ballot

Undecided() is left out: a method must try to elect someone everywhere. The score ballots
are a small fixed set (SCORE_BALLOTS), so that the shares of the voters cached for all
methods stay few (needs()). D20 (yeelab.build.methods.d20) is a method of its own, a
leaf: weak alone, it may tell where others are right inside a Conditional.

restrict_to_plain() narrows the grammar to the plain vocabulary, for a search of methods
that can be explained: PLAIN_NAMED and the trimmed means, each a leaf, joined only by
Conditionals at most MAX_NESTING deep, whose conditions compare those leaves or read Top
and Lead of the first choices or of the mean score.

restrict_to_coarse() narrows it to the coarse vocabulary: Score(6)'s ballot counted in 2, 3
or 6 groups (COARSE_BALLOTS) and the methods burial does not move much. Its leaves are
COARSE_NAMED (and EXTRA_NAMED with extra=True), Coarse 2's mean and the trimmed means of
Coarse 3 and 6; coarse_runoff is the Condorcet winner of the score comparisons of a coarse
ballot among the candidates tied at the top of a trimmed mean (Drawn), its two or three
best, or the winners of two leaves (no runoff, no Conditional), a ballot of any level for
the runoff whatever the level of the trim; the conditions are same, elects, & and | of them, and has_winner: some
trim of Coarse 3 or 6 elects the winner of a method (CoarseTrim). Conditionals at most
PLAIN_NESTING deep, but a chain that repeats one step with one change each time ("where FPTP
elects whom X does, X, else" for one X after another) is as deep as one (CHAINS, nesting).

restrict_to_anchored() narrows it to the anchored vocabulary: scored methods that burial moves
(the mean, the trimmed means of both ends or the low end only, majority judgment, its
quantile 0.4 and the graduated one, all on Score(6)) next to anchors that it moves little or not at all (FPTP, the
two-round system, D20, IRV, the three-round one and the Condorcet winner resistant to a
margin, ANCHORED_NAMED, RESISTANT). They are joined by three kinds of block: a Conditional, a
runoff on the scores of each ballot (score_runoff) among the finalists of a scored method
or of the first choices or the winners of two leaves, and a scored method only among the
finalists of the first choices (highest_among). The conditions are same, elects, & and | of them,
and thresholds of Top and Lead of the first choices or the mean score and of Dominance of the
pairwise margins or the score comparisons. Conditionals at most PLAIN_NESTING deep."""

import itertools
import random
from dataclasses import dataclass, field, fields
from functools import cache

from yeelab.build import (D21, AntiPlurality, BordaCount, Coarse, CoarseTrim, Conditional, DescendingCoalitions,
                          Dominance, Drawn, Eliminate, Highest, Lead, Margins, Pairwise, Plurality, Score,
                          ScoreComparisons, Smith, StrongestPaths, Tally, Top, Unbeaten, Union, Weakest, Winner)
from yeelab.build.blocks import Block, CombinedCondition, Threshold, TrimmedWinnerCondition, WinnerComparison
from yeelab.build.methods import METHODS
from yeelab.build.voters import FIRST, PAIRWISE, PROFILE, Ballots, Graded, Scored, ScoredPairwise

from yeesearch.complexity import Part, changes

SCORE_POWER = 1.5  # as yeelab.build.methods.SCORE_POWER
SCORE_LEVELS = (2, 6)  # approval and the 0 to 5 ballot of the web UI
SCORE_BALLOTS = {levels: Score(levels, power=SCORE_POWER) for levels in SCORE_LEVELS}
TIE_WEIGHTS = (0.0, 1.0)  # of ScoreComparisons: the STAR runoff, and ranked on equal scores
THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7)
FINALISTS = (2, 3)  # of the n highest totals
MAJORITIES = (0.5, 0.55, 0.6)  # of the Smith set
D20 = Highest(Tally(D21(max_positive=2, max_negative=0, ordinal=True)))  # two votes for the first two
COARSE_LEVELS = (2, 3, 6)  # of the coarse ballots: Score(6)'s six scores in groups, and all six
COARSE_BALLOTS = {
    levels: Coarse(Score(6, power=SCORE_POWER, fixed=True), levels=levels)
    for levels in COARSE_LEVELS
}  # of the plain vocabulary (2 and 3) and of the coarse one
TRIMS = (*range(0, 50, 5), 49)  # of a Tally in the plain vocabulary; the median itself is MJ, a method of its own
PLAIN_NAMED = ("fptp", "two_round", "condorcet", "dac", "d20", "mj", "gmj")  # of yeelab.build.methods
PLAIN_NESTING = 2  # Conditionals inside each other in the plain vocabulary, and in the coarse one
CHAINS = False  # whether a chain that repeats one step is as deep as one Conditional (nesting): in the coarse one
COARSE_NAMED = ("fptp", "two_round", "condorcet")  # of yeelab.build.methods: burial moves neither fptp nor two_round much
EXTRA_NAMED = ("d20", "dac", "koth")  # of the coarse vocabulary with extra=True
COARSE_TRIMMED = (3, 6)  # levels of the trimmed means and of has_winner: Coarse 2's trim changes nothing
ANCHORED_NAMED = ("fptp", "two_round", "d20", "irv", "three_round")  # of yeelab.build.methods: burial moves them little
RESISTANT = (0.03, 0.05, 0.08)  # margins of the Condorcet winner that resist burial (methods.resistant: 0.1)
LOW_TRIMS = (10, 20, 30, 40, 50, 60, 70)  # of the trimmed mean that takes voters off the low end only
QUANTILES = (0.4, 0.5)  # of the judgment of Score(6): 0.5 is majority judgment
MAX_DEPTH = 12  # 9 and 40 before 2026-10-28: room for Conditionals in Conditionals
MAX_NODES = 60
MAX_NESTING = MAX_NODES  # of Conditionals: no limit but MAX_NODES, unless restrict_to_plain()


@dataclass(frozen=True)
class Rule:
    """A block's constructor: the types it fills, the types of its children, the values
    each of its parameters can take, and build(params, children) -> block."""

    name: str
    fills: frozenset[str]
    children: tuple[str, ...]
    params: tuple[tuple, ...]
    build: object = field(compare=False, repr=False)


def _rule(name, fills, children, params, build) -> Rule:
    return Rule(name, frozenset(fills.split()), tuple(children.split()), params, build)


WINNERS = "method among"
RULES = {rule.name: rule for rule in [
    # ballots
    _rule("plurality", "ballot", "", (), lambda p, c: Plurality()),
    _rule("antiplurality", "ballot", "", (), lambda p, c: AntiPlurality()),
    _rule("borda_count", "ballot", "", (), lambda p, c: BordaCount()),
    _rule("score", "ballot score", "", (SCORE_LEVELS,), lambda p, c: SCORE_BALLOTS[p[0]]),
    # totals
    _rule("tally", "totals tally mean", "ballot", (), lambda p, c: Tally(c[0])),
    _rule("median", "totals tally", "score", (), lambda p, c: Tally(c[0], statistic="median")),
    _rule("graduated", "totals tally", "score", (), lambda p, c: Tally(c[0], statistic="graduated")),
    _rule("weakest", "totals", "diffs", (), lambda p, c: Weakest(c[0])),
    # diffs
    _rule("margins", "diffs cyclic", "", (), lambda p, c: Margins(Pairwise())),
    _rule("score_comparisons", "diffs cyclic", "score", (TIE_WEIGHTS,),
          lambda p, c: ScoreComparisons(c[0], tie_weight=p[0])),
    _rule("strongest_paths", "diffs", "cyclic", (), lambda p, c: StrongestPaths(c[0])),
    # measures and conditions
    _rule("top", "measure", "mean", (), lambda p, c: Top(c[0])),
    _rule("lead", "measure", "mean", (), lambda p, c: Lead(c[0])),
    _rule("threshold", "condition if", "measure", (THRESHOLDS, (True, False)),
          lambda p, c: Threshold(c[0], p[0], above=p[1])),
    _rule("same", "condition if", "method method", ((True, False),),
          lambda p, c: WinnerComparison(c[0], c[1], equal=p[0])),
    _rule("both", "condition if", "condition condition", (("and", "or"),),
          lambda p, c: CombinedCondition(c[0], c[1], p[0])),
    _rule("elects", "if", "method", (), lambda p, c: c[0]),
    # winners
    _rule("highest", WINNERS, "totals", (), lambda p, c: Highest(c[0])),
    _rule("highest_among", WINNERS, "totals among", (), lambda p, c: Highest(c[0], among=c[1])),
    _rule("eliminate", WINNERS, "tally", (), lambda p, c: Eliminate(c[0], how="min")),
    _rule("eliminate_among", WINNERS, "tally among", (), lambda p, c: Eliminate(c[0], how="min", among=c[1])),
    _rule("eliminate_mean", WINNERS, "mean", (), lambda p, c: Eliminate(c[0], how="mean")),
    _rule("unbeaten", WINNERS, "diffs", (), lambda p, c: Unbeaten(c[0])),
    _rule("runoff", WINNERS, "diffs among", (), lambda p, c: Unbeaten(c[0], among=c[1])),
    _rule("king", WINNERS, "diffs method totals", (), lambda p, c: Unbeaten(c[0], against=c[1], order=c[2])),
    _rule("dac", WINNERS, "", (), lambda p, c: DescendingCoalitions()),
    _rule("d20", WINNERS, "", (), lambda p, c: D20),
    _rule("conditional", WINNERS, "if method method", (), lambda p, c: Conditional(c[0], c[1], c[2])),
    _rule("finalists", "among", "totals", (FINALISTS,), lambda p, c: Highest(c[0], n=p[0])),
    _rule("finalists_among", "among", "totals among", (FINALISTS,), lambda p, c: Highest(c[0], n=p[0], among=c[1])),
    _rule("smith", "among", "cyclic", (MAJORITIES,), lambda p, c: Smith(c[0], majority=p[0])),
    _rule("union", "among", "method method", (), lambda p, c: Union(c[0], c[1])),
]}
TYPES = frozenset().union(*(rule.fills for rule in RULES.values()))
# Coarse(..., levels=2) has two scores, whose trimmed mean orders the candidates as the mean does: a trim would change nothing
TRIMMED_BALLOTS = {6: SCORE_BALLOTS[6], 3: COARSE_BALLOTS[3]}
PLAIN_RULES = {rule.name: rule for rule in [
    *(RULES[name] for name in ("plurality", "tally", "top", "lead", "threshold", "same", "both", "elects", "conditional")),
    _rule("score", "ballot score", "", ((6,),), lambda p, c: SCORE_BALLOTS[p[0]]),
    *(_rule(name, "method", "", (), lambda p, c, method=METHODS[name]: method) for name in PLAIN_NAMED),
    _rule("coarse_2", "method", "", (), lambda p, c: Highest(Tally(COARSE_BALLOTS[2]))),
    _rule("trimmed", "method", "", (tuple(TRIMMED_BALLOTS), TRIMS),
          lambda p, c: Highest(Tally(TRIMMED_BALLOTS[p[0]], trim=p[1]))),
]}
COARSE_RULES = {rule.name: rule for rule in [  # "leaf": a method of no other method, one of the two of a union
    *(RULES[name] for name in ("same", "both", "elects")),
    _rule("conditional", "method", "if method method", (), lambda p, c: Conditional(c[0], c[1], c[2])),
    *(_rule(name, "method leaf", "", (), lambda p, c, method=METHODS[name]: method) for name in COARSE_NAMED),
    _rule("coarse_mean", "method leaf", "", (), lambda p, c: Highest(Tally(COARSE_BALLOTS[2]))),
    _rule("coarse_trimmed", "method leaf", "", (COARSE_TRIMMED, TRIMS),
          lambda p, c: Highest(Tally(COARSE_BALLOTS[p[0]], trim=p[1]))),
    _rule("coarse_runoff", "method", "among", (COARSE_LEVELS, TIE_WEIGHTS),
          lambda p, c: Unbeaten(ScoreComparisons(COARSE_BALLOTS[p[0]], tie_weight=p[1]), among=c[0])),
    _rule("drawn", "among", "", (COARSE_LEVELS, TRIMS), lambda p, c: Drawn(Tally(COARSE_BALLOTS[p[0]], trim=p[1]))),
    _rule("coarse_finalists", "among", "", (COARSE_LEVELS, TRIMS, FINALISTS),
          lambda p, c: Highest(Tally(COARSE_BALLOTS[p[0]], trim=p[1]), n=p[2])),
    _rule("union", "among", "leaf leaf", (), lambda p, c: Union(c[0], c[1])),
    _rule("has_winner", "condition if", "method", (COARSE_TRIMMED,),
          lambda p, c: CoarseTrim(COARSE_BALLOTS[p[0]]).has_winner(c[0])),
]}
EXTRA_RULES = {name: _rule(name, "method leaf", "", (), lambda p, c, method=METHODS[name]: method)
               for name in EXTRA_NAMED}
FIRST_CHOICES = Tally(Plurality())
SCORE_6 = SCORE_BALLOTS[6]
M = Margins(Pairwise())


def _resistant(threshold):
    return Conditional(Threshold(Dominance(M), threshold), Unbeaten(M), METHODS["irv"])


# "leaf": a method that elects by one rule, not by joining others, so that a union of two of them is the
# finalists of a runoff
ANCHORED_RULES = {rule.name: rule for rule in [
    *(RULES[name] for name in ("threshold", "same", "both", "elects", "margins", "score_comparisons", "top", "lead")),
    _rule("conditional", "method", "if method method", (), lambda p, c: Conditional(c[0], c[1], c[2])),
    _rule("score", "ballot score", "", ((6,),), lambda p, c: SCORE_6),
    _rule("first_tally", "mean", "", (), lambda p, c: FIRST_CHOICES),
    _rule("mean_totals", "totals mean", "", (), lambda p, c: Tally(SCORE_6)),
    _rule("trimmed_totals", "totals", "", (TRIMS[1:],), lambda p, c: Tally(SCORE_6, trim=p[0])),
    _rule("low_totals", "totals", "", (LOW_TRIMS,), lambda p, c: Tally(SCORE_6, trim=p[0], side="low")),
    _rule("median_totals", "totals", "", (QUANTILES,), lambda p, c: Tally(SCORE_6, statistic="median", quantile=p[0])),
    _rule("graduated_totals", "totals", "", (), lambda p, c: Tally(SCORE_6, statistic="graduated")),
    _rule("dominance", "measure", "diffs", (), lambda p, c: Dominance(c[0])),
    *(_rule(name, "method leaf", "", (), lambda p, c, method=METHODS[name]: method) for name in ANCHORED_NAMED),
    _rule("resistant", "method leaf", "", (RESISTANT,), lambda p, c: _resistant(p[0])),
    _rule("highest", "method leaf", "totals", (), lambda p, c: Highest(c[0])),
    _rule("highest_among", "method", "totals among", (), lambda p, c: Highest(c[0], among=c[1])),
    _rule("score_runoff", "method", "among", (TIE_WEIGHTS,),
          lambda p, c: Unbeaten(ScoreComparisons(SCORE_6, tie_weight=p[0]), among=c[0])),
    _rule("finalists", "among", "totals", (FINALISTS,), lambda p, c: Highest(c[0], n=p[0])),
    _rule("finalists_first", "among", "", (FINALISTS,), lambda p, c: Highest(FIRST_CHOICES, n=p[0])),
    _rule("union", "among", "leaf leaf", (), lambda p, c: Union(c[0], c[1])),
]}


def _min_depths() -> dict[str, int]:
    """The least depth of a tree of each rule, a leaf being 1."""
    depth = {name: 1 for name, rule in RULES.items() if not rule.children}
    types = frozenset().union(*(rule.fills for rule in RULES.values()))
    by_type = {}
    while len(depth) < len(RULES):
        by_type = {t: min(d for name, d in depth.items() if t in RULES[name].fills)
                   for t in types if any(t in RULES[name].fills for name in depth)}
        for name, rule in RULES.items():
            if name not in depth and all(t in by_type for t in rule.children):
                depth[name] = 1 + max(by_type[t] for t in rule.children)
    return depth


MIN_DEPTH = _min_depths()


def _restrict(rules: dict, chains: bool = False):
    global MAX_NESTING, CHAINS
    CHAINS = chains
    RULES.clear()
    RULES.update(rules)
    MIN_DEPTH.clear()
    MIN_DEPTH.update(_min_depths())
    MAX_NESTING = PLAIN_NESTING


def restrict_to_plain():
    """The grammar of this process from now on, in place for all who imported it, is the
    plain vocabulary (PLAIN_RULES). The workers that score methods do not need to know."""
    _restrict(PLAIN_RULES)


def restrict_to_anchored():
    """As restrict_to_plain(), the anchored vocabulary (ANCHORED_RULES)."""
    _restrict(ANCHORED_RULES)


@cache
def anchored_leaves() -> dict[str, "Node"]:
    """{repr of the method: its tree} of every leaf of the anchored vocabulary: the anchors,
    the Condorcet winner resistant to each margin, and the highest of each scored totals."""
    leaves = {}
    for name, rule in ANCHORED_RULES.items():
        if "leaf" in rule.fills and not rule.children:
            for params in itertools.product(*rule.params):
                leaves.setdefault(repr(rule.build(params, ())), Node(name, params))
    for totals in anchored_totals():
        leaves.setdefault(repr(Highest(build(totals))), Node("highest", (), (totals,)))
    return leaves


@cache
def anchored_totals() -> list["Node"]:
    """The totals of the scored methods of the anchored vocabulary, as trees."""
    out = []
    for name, rule in ANCHORED_RULES.items():
        if "totals" in rule.fills:
            out += [Node(name, params) for params in itertools.product(*rule.params)]
    return out


@cache
def anchored_library() -> dict[str, "Node"]:
    """{repr: tree} of the methods of the anchored vocabulary that need no Conditional, the
    library of its search of Conditionals: the leaves, the scored methods among the finalists
    of the first choices and among those of two anchors, and the runoffs on the scores of each
    ballot (both tie weights) among the finalists of every scored totals and of the first
    choices, and the winners of any two leaves."""
    leaves = list(anchored_leaves().values())
    anchors = [leaf for leaf in leaves if leaf.rule != "highest"]
    first = [Node("finalists_first", (n,)) for n in FINALISTS]
    finalists = [Node("finalists", (n,), (totals,)) for totals in anchored_totals() for n in FINALISTS]
    pairs = lambda group: [Node("union", (), pair) for pair in itertools.combinations(group, 2)]  # noqa: E731
    among = [*first, *finalists, *pairs(leaves)]
    methods = [*leaves, *(Node("highest_among", (), (totals, where))
                          for totals in anchored_totals() for where in (*first, *pairs(anchors))),
               *(Node("score_runoff", (weight,), (where,)) for where in among for weight in TIE_WEIGHTS)]
    return {repr(build_method(node)): node for node in methods}


def restrict_to_coarse(extra: bool = False):
    """As restrict_to_plain(), the coarse vocabulary (COARSE_RULES), and with `extra` D20,
    DAC and KOTH as leaves too (EXTRA_RULES); with chains of one step (CHAINS)."""
    _restrict(COARSE_RULES | (EXTRA_RULES if extra else {}), chains=True)


@cache
def plain_leaves() -> dict[str, "Node"]:
    """{repr of the method: its tree} of every leaf of the plain vocabulary."""
    leaves = [Node(name) for name, rule in PLAIN_RULES.items() if "method" in rule.fills and not rule.children
              and not rule.params]
    leaves += [Node("trimmed", (levels, trim)) for levels in TRIMMED_BALLOTS for trim in TRIMS]
    return {repr(PLAIN_RULES[leaf.rule].build(leaf.params, ())): leaf for leaf in leaves}


@cache
def coarse_leaves() -> dict[str, "Node"]:
    """{repr of the block: its tree} of every leaf of the coarse vocabulary, extra ones
    too: the methods and the candidates of a runoff (among)."""
    leaves = {}
    for rule in (COARSE_RULES | EXTRA_RULES).values():
        if not rule.children:
            for params in itertools.product(*rule.params):
                leaves.setdefault(repr(rule.build(params, ())), Node(rule.name, params))
    return leaves


def comparisons() -> list:
    """The comparisons that decide a final of two methods (yeesearch.finals) in this grammar: of
    the scores of a ballot, those who score both alike abstaining or by their ranking, and of the
    rankings; in the coarse vocabulary those of coarse_runoff. None in the plain one, which has no
    runoff, and in the anchored one, whose library has the final of every two leaves already."""
    if "runoff" not in RULES and "coarse_runoff" not in RULES:
        return []
    ballots, others = (SCORE_BALLOTS, [M]) if "runoff" in RULES else (COARSE_BALLOTS, [])
    return [ScoreComparisons(ballot, tie_weight=weight) for ballot in ballots.values() for weight in TIE_WEIGHTS] + others


def coarse_probes(sources: list[str]) -> list[str]:
    """The conditions has_winner, of each level of COARSE_TRIMMED, of the sources that are
    methods among the leaves of the coarse vocabulary: the conditions it adds to the search
    of Conditionals (yeesearch.conditional)."""
    rules, leaves, out = COARSE_RULES | EXTRA_RULES, coarse_leaves(), []
    for source in sources:
        leaf = leaves.get(source)
        if leaf is not None and "method" in rules[leaf.rule].fills:
            method = rules[leaf.rule].build(leaf.params, ())
            out += [repr(CoarseTrim(COARSE_BALLOTS[levels]).has_winner(method)) for levels in COARSE_TRIMMED]
    return out


@dataclass(frozen=True)
class Node:
    """A rule, its parameters (one value for each of rule.params) and its children."""

    rule: str
    params: tuple = ()
    children: tuple["Node", ...] = ()

    def __repr__(self):
        inner = [repr(value) for value in self.params] + [repr(child) for child in self.children]
        return f"{self.rule}({', '.join(inner)})"


class Invalid(ValueError):
    """A tree whose block the constructors do not accept."""


def build(node: Node):
    """The block of the tree, or Invalid."""
    rule = RULES[node.rule]
    try:
        return rule.build(node.params, [build(child) for child in node.children])
    except (ValueError, TypeError) as error:
        raise Invalid(f"{node!r}: {error}") from error


def build_method(node: Node) -> Winner:
    """build(), and Invalid unless it is a method that elects one candidate."""
    method = build(node)
    if not isinstance(method, Winner) or method.seats != 1:
        raise Invalid(f"{node!r} is not a method electing one candidate")
    return method


def nodes(node: Node) -> int:
    return 1 + sum(nodes(child) for child in node.children)


def depth(node: Node) -> int:
    return 1 + max((depth(child) for child in node.children), default=0)


def nesting(node: Node, around: tuple = ()) -> int:
    """The most Conditionals inside each other, in a branch or a condition. With CHAINS one
    that repeats a step `around` it, those of the Conditionals it is the last branch of, with
    one change is not counted."""
    if node.rule != "conditional":
        return max((nesting(child) for child in node.children), default=0)
    condition, method, last = node.children
    repeated = CHAINS and any(one_change(step, (condition, method)) for step in around)
    return (not repeated) + max(nesting(condition), nesting(method), nesting(last, (*around, (condition, method))))


def one_change(step: tuple[Node, Node], other: tuple[Node, Node]) -> bool:
    """Whether two steps, (condition, method) of a Conditional each, differ by one change:
    one method in the place of another, or one number, wherever it occurs in the step."""
    methods = set()

    def compare(one: Node, two: Node, slot: str):
        if slot == "method":
            methods.update({(one, two)} - {(one, one)})
        elif (one.rule, one.params) != (two.rule, two.params):
            methods.update((None, side) for side in "ab")  # more than one: the conditions are of other kinds
        else:
            for pair in zip(one.children, two.children, RULES[one.rule].children):
                compare(*pair)

    for pair in zip(step, other, ("if", "method")):
        compare(*pair)
    if len(methods) == 1:
        return True
    found = {}
    for one, two in zip(step, other):
        changes(Part.of(build(one)), Part.of(build(two)), found)
    if any(name == "levels" and 2 in values for name, *values in found):  # two groups have no trim
        found = {change: part for change, part in found.items() if change[0] != "trim"}
    return len(found) == 1 and None in found.values()


def size(block) -> int:
    """The number of blocks in a block: the size of a method, whether the grammar can build it or not."""
    return 1 + sum(size(value) for item in fields(block)
                   if isinstance(value := getattr(block, item.name), Block))


def distinct_size(block) -> int:
    """The number of distinct blocks in a block: one that recurs, a method in a condition
    and in a branch or a ballot read twice, counted once, as yeelab.build.methods writes
    it once by name; at most size()."""
    seen = set()

    def walk(part):
        key = repr(part)
        if key not in seen:
            seen.add(key)
            for item in fields(part):
                if isinstance(value := getattr(part, item.name), Block):
                    walk(value)

    walk(block)
    return len(seen)


def check(node: Node, slot: str = "method") -> bool:
    """Whether the tree is typed right in a slot of type `slot`."""
    rule = RULES.get(node.rule)
    return (rule is not None and slot in rule.fills and len(node.params) == len(rule.params)
            and all(value in values for value, values in zip(node.params, rule.params))
            and len(node.children) == len(rule.children)
            and all(check(child, t) for child, t in zip(node.children, rule.children)))


def needs() -> frozenset:
    """Every share of the voters a method of the grammar can read, sincere or buried:
    the voters cached for every configuration (yeesearch.evaluate)."""
    shares = {FIRST, PAIRWISE, PROFILE} | D20.needs | {Ballots(share) for share in D20.needs if isinstance(share, Scored)}
    for ballot in SCORE_BALLOTS.values():
        shares |= {ballot.scored, Graded(ballot.scored), Ballots(ballot.scored)}
        shares |= {ScoredPairwise(ballot.scored, weight) for weight in TIE_WEIGHTS}
    for ballot in COARSE_BALLOTS.values():
        shares |= {ballot.scored, Graded(ballot.scored), Ballots(ballot.scored)}
        shares |= {ScoredPairwise(ballot.scored, weight) for weight in TIE_WEIGHTS}
    return frozenset(shares)

# ---------------------------------------------------------------- random trees


def random_tree(rng: random.Random, slot: str = "method", max_depth: int = 6, full: bool = False,
                room: int | None = None) -> Node:
    """A random tree for a slot of type `slot`, at most `max_depth` deep, or as deep as
    the least tree of the type: "grow" draws any rule that fits, "full" only rules with
    children while they fit. `room`: Conditionals it may still nest, MAX_NESTING at the root."""
    room = MAX_NESTING if room is None else room
    filling = [name for name, rule in RULES.items() if slot in rule.fills and (name != "conditional" or room > 0)]
    max_depth = max(max_depth, min(MIN_DEPTH[name] for name in filling))
    fitting = [name for name in filling if MIN_DEPTH[name] <= max_depth]
    if full:
        inner = [name for name in fitting if RULES[name].children]
        fitting = inner or fitting
    rule = RULES[rng.choice(fitting)]
    params = tuple(rng.choice(values) for values in rule.params)
    room -= rule.name == "conditional"
    return Node(rule.name, params, tuple(random_tree(rng, t, max_depth - 1, full, room) for t in rule.children))


def ramped(rng: random.Random, count: int, depths=range(3, 7)) -> list[Node]:
    """Ramped half-and-half: `count` random methods of the depths, half grown and half full,
    each of at most MAX_NODES nodes and building a method."""
    trees = []
    depths = list(depths)
    while len(trees) < count:
        tree = random_tree(rng, "method", depths[len(trees) % len(depths)], full=len(trees) % 2 == 1)
        if nodes(tree) <= MAX_NODES and valid(tree):
            trees.append(tree)
    return trees


def valid(node: Node) -> bool:
    try:
        build_method(node)
    except Invalid:
        return False
    return nodes(node) <= MAX_NODES and depth(node) <= MAX_DEPTH and nesting(node) <= MAX_NESTING

# ---------------------------------------------------------------- positions and edits


def positions(node: Node, slot: str = "method", path: tuple[int, ...] = ()):
    """(path, subtree, type of its slot) of every subtree, the root first."""
    yield path, node, slot
    for k, (child, t) in enumerate(zip(node.children, RULES[node.rule].children)):
        yield from positions(child, t, (*path, k))


def subtree(node: Node, path: tuple[int, ...]) -> Node:
    for k in path:
        node = node.children[k]
    return node


def put(node: Node, old: Node, new: Node) -> Node:
    """The tree with `new` in the place of `old`, wherever it occurs."""
    return new if node == old else Node(node.rule, node.params, tuple(put(child, old, new) for child in node.children))


def replaced(node: Node, path: tuple[int, ...], new: Node) -> Node:
    """The tree with the subtree at `path` replaced by `new`."""
    if not path:
        return new
    children = list(node.children)
    children[path[0]] = replaced(children[path[0]], path[1:], new)
    return Node(node.rule, node.params, tuple(children))

# ---------------------------------------------------------------- from blocks


def from_block(block, slot: str = "method") -> Node | None:
    """The tree of a block the grammar can build, typed for `slot`; None for any other."""
    try:
        node = _from_block(block, slot)
    except _Unknown:
        return None
    return node if check(node, slot) else None


class _Unknown(Exception):
    pass


def _anchored_totals(block: Tally) -> Node:
    """The tree of a Tally of the anchored vocabulary: the first choices, or the mean, the
    trimmed mean, the low-trimmed mean, the quantile judgment or the graduated one of Score(6)."""
    if repr(block) == repr(FIRST_CHOICES):
        return Node("first_tally")
    if block.ballot != SCORE_6:
        raise _Unknown(repr(block))
    if block.statistic == "median":
        return Node("median_totals", (block.quantile,))
    if block.statistic == "graduated":
        return Node("graduated_totals")
    if not block.trim:
        return Node("mean_totals")
    return Node("low_totals" if block.side == "low" else "trimmed_totals", (block.trim,))


def _from_block(block, slot: str) -> Node:  # noqa: C901 -- one case per block
    match block:
        case Tally() if "score_runoff" in RULES:
            return _anchored_totals(block)
        case Plurality():
            return Node("plurality")
        case AntiPlurality():
            return Node("antiplurality")
        case BordaCount():
            return Node("borda_count")
        case Score() if type(block) is Score and SCORE_BALLOTS.get(block.levels) == block:
            return Node("score", (block.levels,))
        case Tally(statistic="mean", trim=0):
            return Node("tally", (), (_from_block(block.ballot, "ballot"),))
        case Tally(statistic="median"):
            return Node("median", (), (_from_block(block.ballot, "score"),))
        case Tally(statistic="graduated"):
            return Node("graduated", (), (_from_block(block.ballot, "score"),))
        case Weakest():
            return Node("weakest", (), (_from_block(block.diffs, "diffs"),))
        case Margins(shares=Pairwise()):
            return Node("margins")
        case ScoreComparisons():
            return Node("score_comparisons", (float(block.tie_weight),), (_from_block(block.ballot, "score"),))
        case StrongestPaths():
            return Node("strongest_paths", (), (_from_block(block.diffs, "cyclic"),))
        case Top():
            return Node("top", (), (_from_block(block.totals, "mean"),))
        case Lead():
            return Node("lead", (), (_from_block(block.totals, "mean"),))
        case Threshold():
            return Node("threshold", (block.threshold, block.above), (_from_block(block.measure, "measure"),))
        case WinnerComparison():
            return Node("same", (block.equal,), (_from_block(block.first, "method"), _from_block(block.second, "method")))
        case CombinedCondition():
            return Node("both", (block.operator,),
                        (_from_block(block.first, "condition"), _from_block(block.second, "condition")))
        case Winner() if slot == "if":
            return Node("elects", (), (_from_block(block, "method"),))
        case Dominance():
            return Node("dominance", (), (_from_block(block.diffs, "diffs"),))
        case Winner() if "score_runoff" in RULES and repr(block) in anchored_leaves():
            leaf = anchored_leaves()[repr(block)]
            if slot in RULES[leaf.rule].fills:
                return leaf
            raise _Unknown(repr(block))
        case Unbeaten(diffs=ScoreComparisons(ballot=Score() as ballot), against=None) if (
                "score_runoff" in RULES and block.among is not None and type(ballot) is Score
                and SCORE_BALLOTS.get(ballot.levels) == ballot):
            return Node("score_runoff", (float(block.diffs.tie_weight),), (_from_block(block.among, "among"),))
        case Highest(n=n, among=None) if ("score_runoff" in RULES and n > 1 and isinstance(block.totals, Tally)
                                          and repr(block.totals) == repr(FIRST_CHOICES)):
            return Node("finalists_first", (n,))
        case Winner() if "trimmed" in RULES and repr(block) in plain_leaves():
            return plain_leaves()[repr(block)]
        case Winner() if "coarse_runoff" in RULES and repr(block) in coarse_leaves():
            leaf = coarse_leaves()[repr(block)]
            if leaf.rule in RULES and slot in RULES[leaf.rule].fills:
                return leaf
            raise _Unknown(repr(block))
        case Unbeaten(diffs=ScoreComparisons(ballot=Coarse() as ballot), against=None) if (
                "coarse_runoff" in RULES and block.among is not None and COARSE_BALLOTS.get(ballot.levels) == ballot):
            return Node("coarse_runoff", (ballot.levels, float(block.diffs.tie_weight)),
                        (_from_block(block.among, "among"),))
        case TrimmedWinnerCondition() if "has_winner" in RULES:
            return Node("has_winner", (block.ballot.levels,), (_from_block(block.method, "method"),))
        case Highest() if repr(block) == repr(D20):
            return Node("d20")
        case Highest():
            totals = _from_block(block.totals, "totals")
            among = () if block.among is None else (_from_block(block.among, "among"),)
            if block.n == 1:
                return Node("highest_among" if among else "highest", (), (totals, *among))
            return Node("finalists_among" if among else "finalists", (block.n,), (totals, *among))
        case Eliminate(how="min", until=1):
            tally = _from_block(block.totals, "tally")
            if block.among is None:
                return Node("eliminate", (), (tally,))
            return Node("eliminate_among", (), (tally, _from_block(block.among, "among")))
        case Eliminate(how="mean", until=1, among=None):
            return Node("eliminate_mean", (), (_from_block(block.totals, "mean"),))
        case Unbeaten(against=None, among=None):
            return Node("unbeaten", (), (_from_block(block.diffs, "diffs"),))
        case Unbeaten(against=None):
            return Node("runoff", (), (_from_block(block.diffs, "diffs"), _from_block(block.among, "among")))
        case Unbeaten():
            return Node("king", (), (_from_block(block.diffs, "diffs"), _from_block(block.against, "method"),
                                     _from_block(block.order, "totals")))
        case DescendingCoalitions():
            return Node("dac")
        case Conditional():
            return Node("conditional", (), (_from_block(block.condition, "if"),
                                            _from_block(block.when_true, "method"),
                                            _from_block(block.when_false, "method")))
        case Smith():
            return Node("smith", (block.majority,), (_from_block(block.diffs, "cyclic"),))
        case Union():
            return Node("union", (), (_from_block(block.first, "method"), _from_block(block.second, "method")))
    raise _Unknown(repr(block))
