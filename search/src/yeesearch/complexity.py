"""What J charges a method for (evaluate.objective): how long it takes to describe it, after
Kolmogorov, who called the complexity of a thing the length of the shortest program that makes it.
That length cannot be computed, and depends on the language, so this is the length of one
description, in the language of the blocks of yeelab.build, in operations (definitions.py):

    what is inside the blocks   the OPERATIONS of the definition of every kind of block the
                                method uses, once however often it uses it: DAC is one block, but
                                longer inside than the three of FPTP; Unbeaten and Dominance have
                                those of Weakest and Highest (WORST)
    what is written             WORD for every block, but not for a Tally, Weakest or Union,
                                without which no ballot or comparison gives a winner; the
                                blocks written before are named, not written again, and a part
                                that repeats one written before with a change costs only WORD
                                for each thing that changes (a number, a method, wherever
                                it occurs in the part): the same step for Coarse 2, 3 and 6 is
                                one step and its changes, not three steps
    what is hard to follow      NEST words for every Conditional around another one, but where
                                one of the two repeats another with a change (a step repeated is
                                a list, not a nest); AMONG words for every among= each time it
                                occurs: the genetic programming copied subtrees in chains of them
    a second vote               SECOND_VOTE * UNIT once for a method with SecondRound in it, however often

all over UNIT, so that a method the search finds costs about what it did before 2026-12-28, when
every block counted the same and a repeated part was paid for in full."""

from dataclasses import dataclass, fields

from yeelab.build import Conditional, Highest, SecondRound, Tally, Unbeaten, Weakest
from yeelab.build.blocks import Block, D21, Eliminate, Union

from yeesearch.definitions import OPERATIONS

WORD = 6  # operations that a block written in a method, or a change of a part repeated, counts as
UNIT = 11  # operations of one unit of complexity: the median of 1000 methods found stays what it was
NEST = 2  # words a Conditional costs more for each Conditional it is nested in
AMONG = 1  # words every among= costs more, each time it occurs
# Units of complexity that a second vote costs. Not measured but chosen, about what all of search_11 costs (9.6): the
# length of the description does not see that everyone has to come to the polls twice.
SECOND_VOTE = 10
FREE = (Tally, Weakest, Union)
# The candidate who does best in their worst comparison: the winner of minimax, and the Condorcet winner where that
# comparison is won. So the two cost the same, alone and inside a method; the check that it is won is left out.
WORST = ("weakest", "highest")
DEFINED = {  # the definitions of the blocks by their type, but of those that depend on their parameters (inside)
    "Plurality": ("plurality",), "AntiPlurality": ("antiplurality",), "BordaCount": ("borda",), "Score": ("score",),
    "Coarse": ("score", "coarse"), "Margins": ("margins",), "Pairwise": (), "ScoreComparisons": ("score_comparisons",),
    "StrongestPaths": ("strongest_paths",), "Weakest": ("weakest",), "Top": ("top",), "Lead": ("lead",),
    "Dominance": WORST, "Threshold": ("threshold",), "WinnerComparison": ("same",),
    "CombinedCondition": ("both",), "TrimmedWinnerCondition": ("some_trim_elects", "trimmed"), "Drawn": ("drawn",),
    "Smith": ("smith",), "DescendingCoalitions": ("coalitions",), "Bucklin": ("bucklin",),
    "Conditional": ("conditional",), "Union": ("union",), "Others": ("others",), "Undecided": ()}
UNDEFINED = max(OPERATIONS.values())  # of a block without a definition: a D21 with minus votes, not in the grammar


def inside(block) -> dict[str, int]:
    """{definition: its operations} of what is inside a block, not of the blocks it holds."""
    match block:
        case Tally():
            names = ("trimmed" if block.trim else "tally" if block.statistic == "mean" else block.statistic,)
        case Highest():
            names = ("highest_few",) if block.n > 1 else ("highest",)
        case Eliminate():
            names = {"min": ("eliminate_lowest",), "mean": ("eliminate_mean",), "all": ("highest_few",)}[block.how]
        case D21(ordinal=True):
            names = ("closest",)
        case Unbeaten():
            names = WORST if block.against is None else (*WORST, "king")
        case SecondRound():  # as the runoff of the same two, Unbeaten(Margins(Pairwise()), among=...), and the vote
            return {"second vote": SECOND_VOTE * UNIT} | {name: OPERATIONS[name] for name in ("margins", *WORST)}
        case _:
            names = DEFINED.get(type(block).__name__)
            if names is None:
                return {type(block).__name__: UNDEFINED}
    return {name: OPERATIONS[name] for name in names}


@dataclass(frozen=True, eq=False)
class Part:
    """A block of a method with the parts it holds, by name; `key` its expression, `size` its blocks."""

    key: str
    kind: str
    params: tuple
    parts: tuple[tuple[str, "Part"], ...]
    words: int
    size: int
    inside: dict[str, int]
    conditional: bool

    @classmethod
    def of(cls, block) -> "Part":
        values = [(item.name, getattr(block, item.name)) for item in fields(block)]
        parts = tuple((name, cls.of(value)) for name, value in values if isinstance(value, Block))
        params = tuple((name, value) for name, value in values if not isinstance(value, Block) and name != "fixed")
        return cls(repr(block), type(block).__name__, params, parts, int(not isinstance(block, FREE)),
                   1 + sum(part.size for _, part in parts), inside(block), isinstance(block, Conditional))

    def all(self, found: dict[str, "Part"] | None = None) -> dict[str, "Part"]:
        """{expression: part} of the distinct parts of this one, and itself."""
        found = {} if found is None else found
        if self.key not in found:
            found[self.key] = self
            for _, part in self.parts:
                part.all(found)
        return found


def changes(old: Part, new: Part, found: dict) -> dict:
    """What of `old` is replaced to get `new`: {(old, new): the part put in, None of a number}; what
    changes alike in several places is one change."""
    if old.key == new.key:
        return found
    if old.kind == new.kind and [name for name, _ in old.parts] == [name for name, _ in new.parts]:
        for (name, a), (_, b) in zip(old.params, new.params):
            if a != b:
                found[name, a, b] = None
        for (_, a), (_, b) in zip(old.parts, new.parts):
            changes(a, b, found)
    else:
        found[old.key, new.key] = new
    return found


def _whole(part: Part, seen: dict, around: int = 0) -> int:
    """The words of the parts of `part` not `seen`, written in full, with NEST for the Conditionals
    around each Conditional: `around` of them around `part`."""
    done, words = set(seen), 0

    def walk(part: Part, around: int):
        nonlocal words
        if part.key not in done:
            done.add(part.key)
            words += part.words + NEST * around * part.conditional
            for _, inner in part.parts:
                walk(inner, around + part.conditional)

    walk(part, around)
    return words


def _repeats(part: Part, seen: dict, around: int) -> tuple[int, list[Part]] | None:
    """The fewest changes that make `part` of one `seen` (their number, the parts put in), or None
    where writing it in full takes no more words."""
    fewest, best = _whole(part, seen, around), None
    for old in seen.values():
        if old.kind == part.kind and old.size > 1:
            found = changes(old, part, {})
            put = [new for new in found.values() if new is not None]
            if any(new.key == part.key for new in put):
                continue
            words = len(found) + sum(_whole(new, seen, around + part.conditional) for new in put)
            if words < fewest:
                fewest, best = words, (len(found), put)
    return best


def _written(part: Part, seen: dict, repeated: set, around: int = 0) -> int:
    """The words it takes to write `part` after the parts `seen`, to which its own are added, without
    NEST; the keys of those written as the change of another are added to `repeated`."""
    if part.key in seen:
        return 0
    within = around + part.conditional

    def change(count: int, put: list[Part]) -> int:
        repeated.add(part.key)
        words = count + sum(_written(new, seen, repeated, within) for new in sorted(put, key=lambda new: -new.size))
        part.all(seen)
        return words

    if (best := _repeats(part, seen, around)) is not None:
        return change(*best)
    words = 0
    for k, (_, inner) in enumerate(sorted(part.parts, key=lambda item: -item[1].size)):
        words += _written(inner, seen, repeated, within)
        # the largest part of a Conditional first: the step around a chain may be a change of a step in it
        if k == 0 and part.conditional and (best := _repeats(part, seen, around)) is not None:
            return words + change(*best)
    seen[part.key] = part
    return words + part.words


def _nested(part: Part, repeated: set) -> int:
    """How many Conditionals are around each Conditional, added up, where its expression first occurs, without
    those `repeated`."""
    seen, total = set(), 0

    def walk(part: Part, around: int):
        nonlocal total
        if part.key not in seen:
            seen.add(part.key)
            own = part.conditional and part.key not in repeated
            total += around * own
            for _, inner in part.parts:
                walk(inner, around + own)

    walk(part, 0)
    return total


def among_count(block) -> int:
    """The number of among= set in a block, each occurrence, a subtree that recurs as often as it does."""
    return sum((item.name == "among") + among_count(value) for item in fields(block)
               if isinstance(value := getattr(block, item.name), Block))


def after(new: Part, old: Part) -> float:
    """What `new` costs, in units of complexity, in a method that has `old`: a word for every change
    and what is new in it."""
    words = _written(new, old.all(), set())
    have = {name for part in old.all().values() for name in part.inside}
    more = {name: cost for part in new.all().values() for name, cost in part.inside.items() if name not in have}
    return (WORD * words + sum(more.values())) / UNIT


def pieces(block) -> dict[str, float]:
    """{piece: its complexity} of what a method pays for once however often it uses it: every
    distinct part and every definition. Two methods together pay for those they share once."""
    out = {}
    for key, part in Part.of(block).all().items():
        out[key] = WORD * part.words / UNIT
        out |= {f"def {name}": operations / UNIT for name, operations in part.inside.items()}
    return out


def description(block) -> tuple[int, int]:
    """(the words it takes to write a method, the operations inside its blocks)."""
    whole, repeated = Part.of(block), set()
    words = _written(whole, {}, repeated) + NEST * _nested(whole, repeated)
    definitions = {name: operations for part in whole.all().values() for name, operations in part.inside.items()}
    return min(words, _whole(whole, {})) + AMONG * among_count(block), sum(definitions.values())


def complexity(block) -> float:
    """The complexity of a method, in units of J's NODE_COST."""
    words, operations = description(block)
    return round((WORD * words + operations) / UNIT, 2)
