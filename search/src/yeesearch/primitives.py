"""The library of primitive methods that the search of Conditionals (yeesearch.conditional)
composes: every method of the grammar up to MAX_SIZE blocks, enumerated, the methods of
yeelab.build.methods the grammar can build and the best methods of the GP runs. For each
one, its map: the winner at every point of every configuration of a set, in each of the
states of the voters that the scenarios of J follow from (evaluate.STATES: sincerely, and
where some of them vote tactically), CYCLE (-1) where no one wins, the grids of evaluate.SHARES of
the voters burying one below another, as one grid of more rows. And the measures Top and Lead that
the threshold conditions read, in each state.

The states are pointwise: a poll names the frontrunners at every point among the sincere
voters, and a pushover, whatever the method, which then runs on the tactical voters of the point. So
Conditional(c, A, B) elects in a state where(c, A, B) of what c, A and B give in it, and
the maps of the primitives give the maps of any Conditional of them, without running a
block. Its winner against the answered tactics then follows from its own winners in the states
and the frontrunners at each point (evaluate.elected), which are kept beside the measures. A
source may be a condition too (Holds): where it holds, its map elects 0; or a runoff of the
same two candidates everywhere (Both), for the finals of two methods (yeesearch.finals).

The maps of a set are kept in a directory (MapStore), a file for every configuration and
batch of methods, so that a stopped computation goes on where it stopped; a worker holds
the voters of one configuration at a time."""

import itertools
import json
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pebble import ProcessExpired

from yeelab.build import AntiPlurality, BordaCount, Lead, Plurality, Tally, Top, Winner
from yeelab.build.blocks import Condition, Measure
from yeelab.build.methods import METHODS
from yeelab.margin import regions
from yeelab.voting import CYCLE

from yeesearch.configs import SETS, voters
from yeesearch.evaluate import BURIED, SHARES, STATES, Batch, Prepared
from yeesearch.grammar import RULES, SCORE_BALLOTS, Invalid, Node, build_method, from_block, size
from yeesearch.pool import Workers, parse

MAX_SIZE = 8  # blocks of the enumerated methods: 11324 methods; 9 would add 91777
OWN = {name: 0 if name == "elects" else 1 if rule.children else size(rule.build(tuple(v[0] for v in rule.params), []))
       for name, rule in RULES.items()}  # blocks of a rule itself: of a leaf, all it builds (Margins(Pairwise()), D20)
BALLOTS = (Plurality(), AntiPlurality(), BordaCount(), *SCORE_BALLOTS.values())  # of the grammar's "mean"
MEASURES = tuple(kind(Tally(ballot)) for kind in (Top, Lead) for ballot in BALLOTS)
TASK_TIMEOUT = 3600.0  # seconds for every method of the library on one configuration

# ---------------------------------------------------------------- the methods


def _compositions(total: int, parts: int):
    """Every way to write `total` as `parts` positive numbers, in order."""
    if parts == 0:
        if total == 0:
            yield ()
        return
    for first in range(1, total - parts + 2):
        for rest in _compositions(total - first, parts - 1):
            yield first, *rest


def trees(slot: str, blocks: int, memo: dict | None = None) -> list[Node]:
    """Every tree of the grammar for a slot of type `slot` whose block has `blocks`
    blocks (grammar.size), whether the constructors accept it or not."""
    memo = {} if memo is None else memo
    if (slot, blocks) in memo:
        return memo[slot, blocks]
    out = []
    for name, rule in RULES.items():
        rest = blocks - OWN[name]
        if slot not in rule.fills or rest < 0 or (rest > 0) != bool(rule.children):
            continue
        params = list(itertools.product(*rule.params))
        if not rule.children:
            out += [Node(name, values) for values in params]
            continue
        for sizes in _compositions(rest, len(rule.children)):
            children = [trees(t, k, memo) for t, k in zip(rule.children, sizes)]
            out += [Node(name, values, combo) for combo in itertools.product(*children) for values in params]
    memo[slot, blocks] = out
    return out


def enumerated(max_size: int = MAX_SIZE) -> list[str]:
    """The sources of every method of the grammar of at most `max_size` blocks, the
    smallest first."""
    memo, sources = {}, {}
    for blocks in range(1, max_size + 1):
        for node in trees("method", blocks, memo):
            try:
                sources.setdefault(repr(build_method(node)), None)
            except Invalid:
                pass
    return list(sources)


def known() -> dict[str, str]:
    """{source: name} of the methods of yeelab.build.methods the grammar can build."""
    return {repr(method): name for name, method in METHODS.items() if from_block(method) is not None}


def found(runs: Path, top: int = 50) -> list[str]:
    """The `top` methods of the hall of fame of every GP run in `runs`, by validation J."""
    sources = []
    for hall in sorted(runs.glob("*/hall.json")):
        entries = json.loads(hall.read_text())
        entries.sort(key=lambda e: (e.get("validation") is None, e.get("validation") or 0, e["J"]))
        sources += [entry["method"] for entry in entries[:top]]
    return list(dict.fromkeys(sources))

# ---------------------------------------------------------------- maps


def shape(grid: int) -> tuple[int, int]:
    """That of a map in one state: the grids of every share of burying voters one below another, each of a
    grid's cells' centres and both walls along a side (regions.grid)."""
    side = len(regions.grid(grid, 1)[0])
    return len(SHARES) * side, side


@dataclass(frozen=True, eq=False)
class Measured(Winner):
    """A measure in the place of a winner, so that Batch.states gives it in every state of
    the voters."""

    measure: Measure

    @property
    def needs(self):
        return self.measure.needs

    def evaluate(self, voters):
        value = self.measure.evaluate(voters)
        return value, np.full(value.shape, np.inf)


@dataclass(frozen=True, eq=False)
class Holds(Winner):
    """A condition in the place of a winner, 0 where it holds and CYCLE where not, so that
    its map is that of a method (a source of the library is the repr of a Condition, the
    has_winner of grammar.coarse_probes)."""

    condition: Condition

    @property
    def needs(self):
        return self.condition.needs

    def evaluate(self, voters):
        holds, margin = self.condition.evaluate(voters)
        return np.where(holds, 0, CYCLE), margin

    def __repr__(self):
        return repr(self.condition)


@dataclass(frozen=True)
class Both(Winner):
    """The same two candidates everywhere, by their numbers, those of them that there are."""

    first: int
    second: int
    needs = frozenset()
    seats = None

    def select(self, voters):
        chosen = np.isin(np.arange(voters.n_candidates), (self.first, self.second))
        return np.broadcast_to(chosen, (*voters.shape, len(chosen))), np.full(voters.shape, np.inf)


def config_maps(set_name: str, index: int, grid: int, sources: list[str], measures: bool) -> dict:
    """The maps (S, 11, R, G) int8 of the sources on one configuration of a set, in every
    one of STATES ((R, G) = shape(grid)), the indices of those that fail, and with `measures`
    those of MEASURES (M, 11, R, G) and the frontrunners (R, G, 2) that evaluate.elected
    takes: one task of a worker."""
    prepared = Prepared.of(SETS[set_name]()[index], grid)
    batch = Batch([prepared])
    each = len(STATES), *shape(grid)
    maps = np.full((len(sources), *each), -2, dtype=np.int8)
    failed = []
    for k, source in enumerate(sources):
        try:
            method = parse(source, Both=Both)
            maps[k] = batch.states(Holds(method) if isinstance(method, Condition) else method)[0].reshape(each)
        except Exception:  # noqa: BLE001 -- a method that fails anywhere is left out of the library
            failed.append(k)
    out = {"maps": maps, "failed": failed}
    if measures:
        out["measures"] = np.array([batch.states(Measured(measure))[0].reshape(each) for measure in MEASURES])
        out["frontrunners"] = np.tile(prepared.frontrunners.astype(np.int8), (len(SHARES), 1, 1))
    return out


class MapStore:
    """The maps of methods on the configurations of a set on a grid, in a directory:
    <configuration>.<batch>.npz with the sources and their maps, <configuration>.measures.npz
    with the measures and the frontrunners; `count` only the first configurations of the set."""

    def __init__(self, path: Path, set_name: str, grid: int, count: int | None = None):
        self.path, self.set_name, self.grid = path, set_name, grid
        path.mkdir(parents=True, exist_ok=True)
        self.configs = SETS[set_name]()[:count]
        self.rows: list[dict[str, int]] = []  # of each configuration: {source: row of maps}, -1 failed
        self.maps: list[np.ndarray] = []
        for config in self.configs:
            rows, parts = {}, []
            for file in sorted(path.glob(f"{config.name}.batch-*.npz")):
                with np.load(file) as data:
                    failed = set(json.loads(str(data["failed"])))
                    offset = sum(len(part) for part in parts)
                    for k, source in enumerate(data["sources"]):
                        rows[str(source)] = -1 if k in failed else offset + k
                    parts.append(data["maps"])
            self.rows.append(rows)
            self.maps.append(np.concatenate(parts) if parts
                             else np.zeros((0, len(STATES), *shape(grid)), np.int8))

    @classmethod
    def of(cls, maps: Path, set_name: str, grid: int) -> "MapStore":
        """That of a set on a grid in the directory `maps`, which every run shares: those of
        other voters (configs.voters, evaluate.SHARES) apart, and the maps of before there, in other
        states: without pushovers (2026-12-31, <set>-<grid>-states...), of 30 % burying (<set>-<grid>-states)
        or of one burial (<set>-<grid>)."""
        return cls(maps / f"{set_name}-{grid}-pushovers{voters()}-{BURIED}", set_name, grid)

    def missing(self, sources: list[str]) -> dict[int, list[str]]:
        return {k: [source for source in sources if source not in rows] for k, rows in enumerate(self.rows)}

    def _measures_path(self, index: int) -> Path:
        return self.path / f"{self.configs[index].name}.measures.npz"

    def add(self, index: int, sources: list[str], result: dict):
        name = self.configs[index].name
        batch = len(list(self.path.glob(f"{name}.batch-*.npz")))
        written = self.path / f"{name}.batch-{batch:04d}.tmp"  # not matched by the glob of __init__
        with written.open("wb") as file:
            np.savez(file, sources=np.array(sources), maps=result["maps"], failed=json.dumps(result["failed"]))
        written.rename(self.path / f"{name}.batch-{batch:04d}.npz")
        offset = len(self.maps[index])
        failed = set(result["failed"])
        self.rows[index].update({source: -1 if k in failed else offset + k for k, source in enumerate(sources)})
        self.maps[index] = np.concatenate([self.maps[index], result["maps"]])
        if "measures" in result:
            np.savez(self._measures_path(index), measures=result["measures"], frontrunners=result["frontrunners"])

    def compute(self, sources: list[str], workers: int = 4, log=print):
        """Computes the maps of the sources the store does not have, in the workers, one
        configuration a task."""
        missing = self.missing(sources)
        todo = {k: chunk for k, chunk in missing.items() if chunk or not self._measures_path(k).exists()}
        if not todo:
            return
        log(f"maps of {max(map(len, todo.values()))} methods on {len(todo)} configurations of {self.set_name} "
            f"(grid {self.grid}) to compute")
        pool = Workers(workers)
        try:
            futures = {k: pool.pool.schedule(config_maps, (self.set_name, k, self.grid, chunk,
                                                           not self._measures_path(k).exists()),
                                             timeout=TASK_TIMEOUT) for k, chunk in todo.items()}
            for done, (k, future) in enumerate(futures.items()):
                try:
                    result = future.result()
                except (FutureTimeout, ProcessExpired) as error:
                    raise RuntimeError(f"maps of {self.configs[k].name}: {error!r}") from error
                self.add(k, todo[k], result)
                log(f"  configuration {done + 1}/{len(todo)} {self.configs[k].name}")
        finally:
            pool.close()

    def keep(self, sources: list[str]):
        """Forgets the maps in memory of the others: those of a library take gigabytes."""
        for k, rows in enumerate(self.rows):
            kept = [source for source in dict.fromkeys(sources) if rows.get(source, -1) >= 0]
            self.maps[k] = self.maps[k][[rows[source] for source in kept]]
            self.rows[k] = {source: row for row, source in enumerate(kept)}

    def stacked(self, sources: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(maps (P, 11, K, R, G) int8 of the sources, ok (P,) bool: computed and
        nowhere failed); the store must have every source."""
        rows = np.array([[rows[source] for rows in self.rows] for source in sources], dtype=np.int64).reshape(
            len(sources), len(self.configs))
        ok = (rows >= 0).all(axis=1)
        maps = np.stack([self.maps[k][np.maximum(rows[:, k], 0)] for k in range(len(self.configs))], axis=2)
        return maps, ok

    def measures(self) -> tuple[np.ndarray, np.ndarray]:
        """The measures (M, 11, K, R, G) and the frontrunners (K, R, G, 2)."""
        found = [np.load(self._measures_path(k)) for k in range(len(self.configs))]
        return (np.stack([each["measures"] for each in found], axis=2),
                np.stack([each["frontrunners"] for each in found]))
