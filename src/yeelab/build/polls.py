"""Who the two frontrunners are that the voters bury and compromise against, as the `poll`
of Burial and Compromise (strategic.py).

By default a poll asks for first choices (strategic.POLL). Most methods do not go by
them: the winner can be a candidate whom few voters rank first and most rank second, who
is then no frontrunner, and whom no one buries. own_poll(method) is the poll by the count
of the method itself: the two highest mean scores for Score, the last two left for
Nanson's method.

Burial changes no first choice, but it does change the other counts, and so do the other
strategies. Sincere(poll) reads the voters as they are before any of them, so that all the
strategies of a method have the same frontrunners:

    poll = own_poll(borda)
    Bullet(Burial(Compromise(borda, share=0.4, poll=poll), share=0.2, poll=poll), share=0.3)
"""

from dataclasses import dataclass, fields, is_dataclass, replace

from yeelab.build.blocks import (Drawn, Eliminate, Highest, Result, Score, Tally, Unbeaten, Weakest, Winner,
                                 _expect)
from yeelab.build.methods import score_ballot
from yeelab.build.strategic import Bullet, Burial, Compromise
from yeelab.build.voters import PROFILE, Share, Voters


@dataclass(frozen=True)
class Sincere(Winner):
    """What `poll` chooses among the voters before any of them votes strategically: inside
    a strategy, which hands its method the voters it has moved, the ones they were
    (Voters.sincere); elsewhere the voters themselves."""

    poll: Winner

    def __post_init__(self):
        _expect(self, self.poll, Winner, "a Winner")

    @property
    def seats(self) -> int | None:
        return self.poll.seats

    @property
    def needs(self) -> frozenset[Share]:
        return self.poll.needs

    def _before(self, voters: Voters) -> Voters:
        if voters.sincere is None:
            return voters
        # without what the poll does not read, which would only be copied
        profile = {} if PROFILE in self.needs else {"probs": None, "bullet": None}
        return replace(voters.sincere, strips=None, **profile).at(voters.points)

    def select(self, voters: Voters) -> Result:
        return self.poll.select(self._before(voters))

    def evaluate(self, voters: Voters) -> Result:
        return self.poll.evaluate(self._before(voters))

    def __repr__(self):
        return f"Sincere({self.poll!r})"


def own_poll(method: Winner) -> Sincere:
    """The poll by the count of `method` itself, among sincere voters:

        the highest totals, Highest(totals)      the two highest
        an elimination, Eliminate(tally, how)    the last two left
        a runoff between two finalists,          the finalists
        Unbeaten(diffs, among=two of them)
        the candidate no one beats,              the two with the smallest worst defeat
        Unbeaten(diffs)
        a strategy around a method               that method's

    each among the same candidates as in the method. The winner is always one of the two.
    Any other method is put together from several and has no count of its own: there the two
    with the highest mean scores, on the method's first Score ballot, or
    methods.score_ballot if it has none. Its winner is nearly always one of these."""
    if isinstance(method, Bullet | Burial | Compromise):
        return own_poll(method.method)
    if isinstance(method, Drawn):
        return Sincere(Highest(method.totals, n=2))
    if isinstance(method, Eliminate) and method.until == 1:
        two = (Highest(method.totals, n=2, among=method.among) if method.how == "all"
               else Eliminate(method.totals, how=method.how, until=2, among=method.among))
        if _leaves_two(two):
            return Sincere(two)
    if isinstance(method, Unbeaten) and method.against is None:
        if method.among is None:
            return Sincere(Highest(Weakest(method.diffs), n=2))
        if _leaves_two(method.among):
            return Sincere(method.among)
    return Sincere(Highest(Tally(next(_scores(method), score_ballot)), n=2))


def _leaves_two(finalists: Winner) -> bool:
    """Whether two candidates are chosen at every point: the two highest totals, or the last
    two left, of all candidates or of others as sure to be at least two."""
    if finalists.seats != 2:
        return False
    while isinstance(finalists, Eliminate) and finalists.until >= 2:
        if finalists.among is None:
            return True
        finalists = finalists.among
    return False


def _scores(block):
    """The Score ballots nested in a method, in the order it is written."""
    if type(block) is Score:
        yield block
    elif is_dataclass(block):
        for part in fields(block):
            yield from _scores(getattr(block, part.name))
