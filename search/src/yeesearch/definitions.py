"""What is inside a block of yeelab.build: each one written the shortest plain way, all in one style,
for a few voters and candidates in dicts and sets. They are never run by the search. The complexity
of a method (yeesearch.complexity) counts their OPERATIONS, so that a block that does more inside
costs more, and the tests check that they elect whom the blocks do.

    d       a voter: {candidate: its distance}, `voters` a list of them
    v       a ballot: {candidate: points}, `votes` a list of them
    C       the set of the candidates
    t, s    totals {candidate: number}, and comparisons {(c, e): how much c is ahead of e}"""

import ast
import inspect
import textwrap
from itertools import combinations


def sign(x):
    return (x > 0) - (x < 0)

# ---------------------------------------------------------------- ballots


def plurality(d, C):
    return {c: c == min(C, key=d.get) for c in C}


def antiplurality(d, C):
    return {c: c != max(C, key=d.get) for c in C}


def borda(d, C):
    return {c: sum(d[e] > d[c] for e in C) for c in C}


def score(d, C, levels, power):
    near, far = min(d.values()), max(d.values())
    return {c: round((levels - 1) * ((far - d[c]) / (far - near)) ** power) for c in C}


def coarse(v, C, levels):
    return {c: v[c] * levels // 6 for c in C}


def closest(d, C, n):
    return {c: sum(d[e] < d[c] for e in C) < n for c in C}

# ---------------------------------------------------------------- totals and comparisons


def tally(votes, C):
    return {c: sum(v[c] for v in votes) for c in C}


def trimmed(votes, C, k):
    return {c: sum(sorted(v[c] for v in votes)[k:-k]) for c in C}


def median(votes, C):
    def grades(c):
        left = sorted(v[c] for v in votes)
        while left:
            yield left.pop((len(left) - 1) // 2)
    return {c: list(grades(c)) for c in C}


def graduated(votes, C):
    def grade(c):
        given = sorted(v[c] for v in votes)
        half = len(given) / 2
        m = given[int(half)]
        return m + (half - given.index(m)) / given.count(m)  # and 1/2 less, which orders no one
    return {c: grade(c) for c in C}


def margins(voters, C):
    return {(c, e): sum(sign(d[e] - d[c]) for d in voters) for c in C for e in C}


def score_comparisons(votes, C):
    return {(c, e): sum(sign(v[c] - v[e]) for v in votes) for c in C for e in C}


def strongest_paths(s, C):
    p = dict(s)
    for f in C:
        for c in C:
            for e in C:
                p[c, e] = max(p[c, e], min(p[c, f], p[f, e]))
    return {(c, e): p[c, e] - p[e, c] for c in C for e in C}


def weakest(s, C):
    return {c: min(s[c, e] for e in C if e != c) for c in C}

# ---------------------------------------------------------------- measures and conditions


def top(t):
    return max(t.values()) / sum(t.values())


def lead(t):
    second, first = sorted(t.values())[-2:]
    return (first - second) / sum(t.values())


def dominance(s, C):
    return max(min(s[c, e] for e in C if e != c) for c in C)


def threshold(measure, limit):
    return measure > limit


def same(a, b):
    return a == b


def both(p, q):
    return p and q


def some_trim_elects(votes, C, w):
    return any(max(C, key=trimmed(votes, C, k).get) == w for k in range(1, len(votes) // 2))

# ---------------------------------------------------------------- winners


def highest(t, C):
    return max(C, key=t.get)


def highest_few(t, C, n):
    return set(sorted(C, key=t.get)[-n:])


def drawn(t, C):
    return {c for c in C if t[c] == max(t.values())}


def eliminate_lowest(count, C):
    while len(C) > 1:
        C = C - {min(C, key=count(C).get)}
    return C


def eliminate_mean(count, C):
    while len(C) > 1:
        t = count(C)
        C = {c for c in C if t[c] > sum(t.values()) / len(C)}
    return C


def unbeaten(s, C):
    return {c for c in C if all(s[c, e] > 0 for e in C if e != c)}


def king(s, C, a, t):
    ahead = {c for c in C if s[c, a] > 0}
    return max(ahead, key=t.get) if ahead else a


def smith(s, C):
    return next(set(T) for k in range(1, len(C) + 1) for T in combinations(C, k)
                if all(s[c, e] > 0 for c in T for e in C - set(T)))


def coalitions(voters, C):
    def share(T):
        return sum(max(d[c] for c in T) < min(d[e] for e in C - T) for d in voters)
    left = C
    for T in sorted((set(T) for k in range(1, len(C)) for T in combinations(C, k)), key=share, reverse=True):
        left = left & T or left
    return left


def bucklin(voters, C):
    for k in range(1, len(C) + 1):
        t = {c: sum(sum(d[e] < d[c] for e in C) < k for d in voters) for c in C}
        if max(t.values()) > len(voters) / 2:
            return max(C, key=t.get)


def conditional(q, a, b):
    return a if q else b


def union(a, b):
    return {a, b}

# ---------------------------------------------------------------- their size


PLUMBING = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.Expr, ast.Name,
            ast.Constant, ast.Tuple, ast.Attribute, ast.keyword, ast.expr_context, ast.operator, ast.unaryop,
            ast.cmpop, ast.boolop)


def operations(definition) -> int:
    """The operations of a definition: its calls, comparisons, sums, lookups, loops and choices,
    not the names, numbers, assignments and signatures that hold them together."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(definition)))
    return sum(not isinstance(node, PLUMBING) for node in ast.walk(tree))


OPERATIONS = {definition.__name__: operations(definition) for definition in (
    plurality, antiplurality, borda, score, coarse, closest, tally, trimmed, median, graduated, margins,
    score_comparisons, strongest_paths, weakest, top, lead, dominance, threshold, same, both, some_trim_elects, highest,
    highest_few, drawn, eliminate_lowest, eliminate_mean, unbeaten, king, smith, coalitions, bucklin, conditional,
    union)}
