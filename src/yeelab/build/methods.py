"""The voting methods built from blocks (blocks.py), by name, in the order the web UI
lists them (margin/regions.py MARGINS)."""

from yeelab.build.blocks import (
    AntiPlurality,
    BordaCount,
    Bucklin,
    Coarse,
    CoarseTrim,
    D21,
    DescendingCoalitions,
    Dominance,
    Conditional,
    Eliminate,
    Highest,
    Margins,
    Others,
    Pairwise,
    Plurality,
    Score,
    ScoreComparisons,
    SecondRound,
    StrongestPaths,
    Tally,
    Top,
    Unbeaten,
    Undecided,
    Weakest,
    Winner,
    WinnerComparison,
)

fptp = Highest(Tally(Plurality()))                   # first past the post
irv = Eliminate(Tally(Plurality()), how="min")       # instant runoff
dac = DescendingCoalitions()                         # descending acquiescing coalitions
borda = Highest(Tally(BordaCount()))                 # Borda count
baldwin = Eliminate(Tally(BordaCount()), how="min")  # the lowest Borda score out
nanson = Eliminate(Tally(BordaCount()), how="mean")  # every Borda score <= the mean out

P = Pairwise()
M = Margins(P)
# the two with the most first choices, head to head; a tie is a draw (no one)
two_round = Unbeaten(M, among=Highest(Tally(Plurality()), n=2))
schulze = Unbeaten(StrongestPaths(M))                # no one beats them along the strongest paths
condorcet = Unbeaten(M)                              # the Condorcet winner; CYCLE where there is none
minimax = Highest(Weakest(M))                        # the smallest worst defeat
black = Conditional(condorcet != Undecided(), condorcet, borda)  # the Condorcet winner, else Borda
# king of the hill: the fptp winner, or the most first choices among those who beat it
koth = Unbeaten(M, against=fptp, order=Tally(Plurality()))

# the highest mean score, of 0 to 5: each voter's by where the distance is between the
# closest and the farthest candidate, that part of the way to the power SCORE_POWER
SCORE_POWER = 1.5  # the web UI's default; the one power that fits real ballots best (docs/math.pdf)
score_ballot = Score(6, power=SCORE_POWER)
score = Highest(Tally(score_ballot))
# majority judgment on the same ballot: the highest median score, a tie of medians by
# Balinski and Laraki's tie-break for the voters of a point as a distribution
mj = Highest(Tally(score_ballot, statistic="median"))
# graduated majority judgment: the same medians, and a tie of them by the median score plus half
# of (the share of the voters above it - the share below) / the share at it
gmj = Highest(Tally(score_ballot, statistic="graduated"))
# the two best by it in a second round of voting, where the voters come again and no one buries
gmj_second_round = SecondRound(Highest(Tally(score_ballot, statistic="graduated"), n=2))
# the trimmed mean of the same ballot: the mean score of the voters left when TRIM % of
# them are taken off each end, between score (0) and majority judgment (50)
TRIM = 25  # the web UI's default
trimmed = Highest(Tally(score_ballot, trim=TRIM))
# the mean score of the voters left when the TRIM % who give a candidate the least are taken
# off: the lowest scores are where burying voters put theirs
trimmed_low = Highest(Tally(score_ballot, trim=TRIM, side="low"))
# majority judgment at another quantile than the median: the grade 60 % of a candidate's
# voters give at least (0.4), and the one 40 % give at least (0.6)
quantile_40 = Highest(Tally(score_ballot, statistic="median", quantile=0.4))
quantile_60 = Highest(Tally(score_ballot, statistic="median", quantile=0.6))
# Bucklin: first choices, then second ones added, ... until someone has a majority
bucklin = Bucklin()
# the Condorcet winner where it wins every duel by more than RESISTANT of the voters (55 %
# against 45 %), which burying voters do not easily undo; elsewhere instant runoff, which
# burial cannot change
RESISTANT = 0.1
resistant = Conditional(Dominance(M) > RESISTANT, condorcet, irv)
# STAR: the two highest mean scores, head to head on the scores of each ballot (equal
# scores abstain by default); a tie is a draw
star = Unbeaten(ScoreComparisons(score_ballot), among=Highest(Tally(score_ballot), n=2))
# minimax on the same comparisons: the smallest worst defeat on the scores of each ballot, by its
# margin, the votes for less those against: Minmax(margins), not winning votes or MMPO
minimax_score = Highest(Weakest(ScoreComparisons(score_ballot)))

top3 = Highest(Tally(Plurality()), n=3)
top2 = Highest(Tally(AntiPlurality()), n=2, among=top3)
system321 = Unbeaten(ScoreComparisons(Score(3, power=SCORE_POWER, fixed=True)), among=top2)

# Janeček's D21: at most 2 plus votes and 1 minus vote, the minus vote only after 2 plus votes
d21 = Highest(Tally(D21(max_positive=2, max_negative=1, negative_after=2, power=SCORE_POWER)))


#-----------------------------------experimental methods, do not tests-----------------------------------
TESTED = frozenset(globals())  # the names above the wall: the tests check only the methods among them

# the highest trimmed mean of score_ballot's six scores counted in three groups (0-1, 2-3,
# 4-5) and in two (0-2, 3-5): the same ballot, a coarser count (tests/test_coarse.py)
coarse_score_ballot = Score(6, power=SCORE_POWER, fixed=True)
coarse_3_ballot = Coarse(coarse_score_ballot, levels=3)
coarse_2_ballot = Coarse(coarse_score_ballot, levels=2)
coarse_3 = Highest(Tally(coarse_3_ballot, trim=TRIM))
coarse_2 = Highest(Tally(coarse_2_ballot, trim=TRIM))
coarse_3_trim = CoarseTrim(coarse_3_ballot)
coarse_2_trim = CoarseTrim(coarse_2_ballot)

# found by the search (search/, run 2026-10-26: 0.4 sincere + 0.6 burial by 30 %), best
# three on its test set; the web UI lists them in a row of their own (FOUND). Each is a
# runoff on the scores of each ballot, as STAR's, between the winners of two methods
search_1 = Unbeaten(ScoreComparisons(score_ballot), among=mj | condorcet)
search_2 = Unbeaten(ScoreComparisons(score_ballot),
                    among=nanson | Eliminate(Tally(score_ballot, statistic="median"), how="min"))
search_3 = Unbeaten(ScoreComparisons(score_ballot), among=condorcet | dac)
# found by the exhaustive search of the methods up to 8 blocks (search/, run 2026-10-27-conditional):
# the higher mean score of DAC's winner and the Condorcet winner of the score comparisons
search_4 = Highest(Tally(score_ballot), among=dac | Unbeaten(ScoreComparisons(score_ballot)))
FOUND = ("search_1", "search_2", "search_3", "search_4", "search_5", "search_6",  # those from 5 on are below d20
         "search_7", "search_7_1", "search_7_2", "search_7_3", "search_8", "search_9", "search_10",
         "search_11", "search_12")

# a second round of voting, as gmj_second_round, between the winner of score minimax and the best by
# the graduated majority judgment of all the others: of 11 rules for the two finalists the one that
# errs the least where voters bury (search/, 2027-01-01)
minimax_gmj_second_round = SecondRound(
    minimax_score | Highest(Tally(score_ballot, statistic="graduated"), among=Others(minimax_score)))

star_two_round = Unbeaten(ScoreComparisons(score_ballot), among= score | two_round)
finalists = Conditional(
    (fptp == two_round) & (two_round != condorcet),
    when_true=score | condorcet,
    when_false=score | two_round,
)

d20 = Highest(Tally(D21(max_positive=2, max_negative=0, ordinal = True)))

# found by the search of two levels of Conditionals (search/, run 2026-10-28-conditional-b75:
# 0.25 sincere + 0.75 burial by 30 %, geometric pixel medians): Nanson's winner where the
# higher mean score of the two with the most first choices agrees with it; else the
# Condorcet winner of the score comparisons where D20 agrees with it; else the higher
# median score of the two best by minimax
search_5 = Conditional(
    # nanson == ...: written out, as == would put Highest (a kind of Eliminate) first
    WinnerComparison(nanson, Highest(Tally(score_ballot), among=Highest(Tally(Plurality()), n=2)), equal=True),
    when_true=nanson,
    when_false=Conditional(
        Unbeaten(ScoreComparisons(score_ballot)) == d20,
        when_true=d20,
        when_false=Highest(Tally(score_ballot, statistic="median"), among=Highest(Weakest(M), n=2)),
    ),
)
# found by the night search of 2026-10-28 (search/, runs 2026-10-28-night-*: 0.25 sincere +
# 0.75 burial by 30 %, geometric pixel medians, 0.8 around the candidates + 0.2 the whole
# diagram). search_6, by genetic programming from search_5: Nanson's winner where the
# higher mean score of the two with the most first choices agrees with it; else a runoff on
# the scores of each ballot between the higher median score of the two best by mean score
# and D20's winner
search_6 = Conditional(
    WinnerComparison(Highest(Tally(score_ballot), among=Highest(Tally(Plurality()), n=2)), nanson, equal=True),
    when_true=nanson,
    when_false=Unbeaten(ScoreComparisons(score_ballot),
                        among=Highest(Tally(score_ballot, statistic="median"), among=Highest(Tally(score_ballot), n=2))
                        | d20),
)
# search_7, the best method of the grammar up to 8 blocks alone: a runoff counting each
# ballot's ranking where the scores tie (tie weight 1) between MJ's winner and the
# Condorcet winner of the score comparisons
search_7 = Unbeaten(ScoreComparisons(score_ballot, tie_weight=1.0),
                    among=mj | Unbeaten(ScoreComparisons(score_ballot)))
# search_7 with other finalists, put together by hand, not by the search: score minimax, which
# elects that Condorcet winner where there is one and someone in a cycle too; the graduated
# majority judgment in the place of MJ; and both
search_7_1 = Unbeaten(ScoreComparisons(score_ballot, tie_weight=1.0), among=mj | minimax_score)
search_7_2 = Unbeaten(ScoreComparisons(score_ballot, tie_weight=1.0),
                      among=gmj | Unbeaten(ScoreComparisons(score_ballot)))
search_7_3 = Unbeaten(ScoreComparisons(score_ballot, tie_weight=1.0), among=gmj | minimax_score)
# found by the search of 2026-10-29 (search/, run 2026-10-29-gp: as above, and the web UI's
# Setup 2 and Setup 3 weighing three times, a method burying worse than search_6 there
# paying more): of the two with the most first choices, the one fewest voters rank last,
# where the same is chosen among the three best by their worst score comparison; else a
# runoff on the scores of each ballot between the higher median score of the two best by
# mean score and the IRV winner of last places. Six times better than search_6 at burial in
# Setup 2, as good in Setup 3, worse on the test set (J 0.0119 against 0.0104)
search_8 = Conditional(
    WinnerComparison(Highest(Tally(AntiPlurality()), among=Highest(Tally(Plurality()), n=2)),
                     Highest(Tally(AntiPlurality()), among=Highest(Weakest(ScoreComparisons(score_ballot)), n=3)),
                     equal=True),
    when_true=Highest(Tally(AntiPlurality()), among=Highest(Tally(Plurality()), n=2)),
    when_false=Unbeaten(ScoreComparisons(score_ballot),
                        among=Highest(Tally(score_ballot, statistic="median"), among=Highest(Tally(score_ballot), n=2))
                        | Eliminate(Tally(AntiPlurality()), how="min")),
)
# found by the searches of 2026-12-29 with voters' own powers (search/, yee-search conditional,
# powers of the widths 0.3 and 0.4), a tie with minimax_score by J and ahead of it by the error
# alone. search_9, the best on the test set at both widths: score minimax where the highest
# Borda score of its three best agrees, else the higher median score of its two best.
# search_10: majority judgment where the same Borda winner agrees, else score minimax
borda_of_3 = Highest(Tally(BordaCount()), among=Highest(Weakest(ScoreComparisons(score_ballot)), n=3))
search_9 = Conditional(
    WinnerComparison(minimax_score, borda_of_3, equal=True),
    when_true=minimax_score,
    when_false=Highest(Tally(score_ballot, statistic="median"),
                       among=Highest(Weakest(ScoreComparisons(score_ballot)), n=2)),
)
search_10 = Conditional(WinnerComparison(mj, borda_of_3, equal=True), when_true=mj, when_false=minimax_score)
# found by the same search with 40 % of the voters burying, not 30 %: a runoff on the scores of
# each ballot between the winner of the graduated majority judgment and the candidate the most
# voters have among their two best (d20); with another in the place of either it does worse. By J
# ahead of minimax_score where more than some 30 % of the voters bury (0.0118 against 0.0131 at
# 40 %), behind it where fewer do (0.0087 against 0.0076 at 20 %)
search_11 = Unbeaten(ScoreComparisons(score_ballot), among=d20 | gmj)
# the core of the best method found without the cost of the complexity (search/, 2026-12-31):
# where simple methods agree, `approved`; where they do not, a method burial misleads less.
# `approved` errs little where one camp buries and much where both do, so it needs search_9 to
# agree with the elimination of all with at most the mean of the first choices, and two more
# methods to agree with each other; else search_9, and search_11 where no one has the approval
# of a majority. The simplest cut of that method (complexity 89) that keeps most of its lead
approval_ballot = Score(2, power=SCORE_POWER, fixed=True)
approved = Unbeaten(M, against=Highest(Tally(approval_ballot, statistic="graduated")),
                    order=Tally(score_ballot, statistic="graduated"))
search_12 = Conditional(
    Top(Tally(approval_ballot)) > 0.5,
    when_true=Conditional(
        (Eliminate(Tally(Plurality()), how="mean") == search_9)
        & (Unbeaten(ScoreComparisons(approval_ballot), against=d20, order=Tally(Plurality()))
           == Unbeaten(ScoreComparisons(approval_ballot, tie_weight=1.0), among=dac | borda)),
        when_true=approved,
        when_false=search_9,
    ),
    when_false=search_11,
)


sun_two_round = Unbeaten(ScoreComparisons(score_ballot), among = finalists)
score_two = Conditional((fptp == score), when_true=score, when_false=two_round)


smj_fin = Conditional(
   (mj == two_round),
    when_true=mj,
    when_false=score

)
und = Undecided()
smj_two = Unbeaten(ScoreComparisons(score_ballot), among= smj_fin | two_round)
new = Conditional(
    (Highest(Tally(Plurality()), n=2)) == (Highest(Tally(score_ballot), n=2)),
    when_true=two_round,
    when_false = Conditional(
        (score == fptp) & (score == condorcet),
        when_true=score,
        when_false=Conditional(
            trimmed == two_round,
            two_round,
            und
        )
    )
)



exp =  Conditional(
    (coarse_2 == coarse_3) & (coarse_3 == trimmed) & (score == trimmed)&(score==two_round),
    trimmed,
    und
)

three_round = Eliminate(Tally(Plurality()), how="min", among=top3)


score_ballot_2 = Score(2, power=SCORE_POWER, fixed=True)
score_ballot_3 = Score(3, power=SCORE_POWER, fixed=True)
score_ballot_4 = Score(4, power=SCORE_POWER, fixed=True)
score_ballot_6 = Score(6, power=SCORE_POWER, fixed=True)

score_2 = Highest(Tally(score_ballot_2))
score_4 = Highest(Tally(score_ballot_4))
score_6 = Highest(Tally(score_ballot_6))

mj_3 = Highest(Tally(score_ballot_3, statistic="median"))
mj_6 = Highest(Tally(score_ballot_6, statistic="median"))
anti = Highest(Tally(AntiPlurality()))
und =  Undecided()

adhoc = Conditional(
   fptp == score_6,
   when_true=score_6,
   when_false=Conditional(
       two_round == score_6,
       when_true=score_6,
       when_false=Conditional(
          fptp == score_4,
          when_true=score_4,
          when_false=Conditional(
              two_round == score_4,
              when_true=score_4,
              when_false=Conditional(
                  fptp == score_2,
                  when_true=score_2,
                  when_false=Conditional(
                      two_round == score_2,
                      when_true=score_2,
                      when_false= Conditional(
                        fptp == mj_6,
                        when_true=mj_6,
                        when_false=Conditional(
                            two_round == mj_6,
                            when_true=mj_6,
                            when_false=Conditional(
                                fptp == mj_3,
                                when_true=mj_3,
                                when_false=Undecided()
                            )
                        )
                      )
                  )
              )
          )
       )
   )
)


con_fptp = Conditional(
     (Highest(Tally(Plurality()), n=2)) == (Highest(Tally(score_ballot), n=2)),
     when_true=Unbeaten(ScoreComparisons(score_ballot), among=(Highest(Tally(Plurality()), n=2))),
     when_false=Conditional(
         two_round == score_6,
         two_round,
         Conditional(
             (dac == koth)&(koth==mj),
             dac,
             exp
         )
     ),
)

# The methods by name, in the groups and the order the web UI lists them: the known methods
# by their family, then the ones put together by hand here (SKETCHES), then those the
# search found (FOUND).
SKETCHES = ("star_two_round", "smj_two", "new", "adhoc", "exp", "con_fptp")
GROUPS: dict[str, tuple[str, ...]] = {
    "First choices and runoffs": ("fptp", "two_round", "three_round", "irv", "dac", "bucklin"),
    "Borda": ("borda", "baldwin", "nanson"),
    "Condorcet": ("condorcet", "schulze", "minimax", "black", "koth", "resistant"),
    "Score": ("score", "star", "minimax_score", "system321", "d21", "d20"),
    "Median and trimmed scores": ("mj", "gmj", "gmj_second_round", "minimax_gmj_second_round", "quantile_40",
                                  "quantile_60", "trimmed", "trimmed_low", "coarse_3", "coarse_2"),
    "Sketches (built by hand)": SKETCHES,
    "Found by search": FOUND,
}
METHODS: dict[str, Winner] = {name: globals()[name] for names in GROUPS.values() for name in names}
