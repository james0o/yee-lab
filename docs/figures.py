"""Figures and numbers of math.typ.

Run from the repository root: `uv run python docs/figures.py`.
Writes docs/figures/*.png and prints the numbers quoted in the text. Beta voters use
the default spread rule (ranking_cells.SPREAD) except where the rules are compared.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.spatial import ConvexHull, Voronoi
from scipy.special import betainc, ndtr, ndtri
from scipy.stats import beta as beta_dist

from yeelab import normal, ranking_cells
from yeelab.build import (PAIRWISE, Bullet, Burial, Compromise, Graded, Highest, Score, ScoreAvg, ScoreCluster,
                          ScoreDH, Scored, ScoreHybrid, Tally, Voters, Winner, own_poll)
from yeelab.build.judgment import majority_grades, majority_totals
from yeelab.build.methods import METHODS as BUILD_METHODS
from yeelab.build.strategic import POLL
from yeelab.margin.geometric import geometric_median_at, geometric_medians
from yeelab.margin.metrics import FOCUS_REACH, convex_hull, focus_outline, hull_distance
from yeelab.margin.regions import MARGINS, grid, nearest, regions, winners
from yeelab.margin.regions import voters as voters_at
from yeelab.margin.shares import Model, pairwise_shares, ranking_shares
from yeelab.margin.shares import first_choice_shares as first_choice_shares_at
from yeelab.score import RANGE, unscored
from yeelab.voting import CYCLE
from yeelab.web.app import DEVIATION as UI_DEVIATION, DRAG_GRID, FINAL_GRID, UNSUPPORTED

# candidates A-E of the document
CANDIDATES = np.array([[0.6, 0.35], [0.25, 0.4], [0.35, 0.3], [0.5, 0.5], [0.3, 0.7]])
PIXELS = 300
DEVIATION = 0.3
SPREAD = ranking_cells.SPREAD
# the spread rules in the order of the document: default first, legacy last
RULES = ("rms", "mean_abs")
assert set(RULES) == set(ranking_cells.SPREADS) and RULES[0] == SPREAD
# one line style per rule as well as a colour, so a rule is never told by colour alone
RULE_STYLE = {
    "rms": {"color": "#4e79a7", "linestyle": "-"},
    "mean_abs": {"color": "#e15759", "linestyle": ":"},
}
NAMES = "ABCDE"
A, B, C, D, E = range(5)
# the palette of the cell figure in math.typ, black for Condorcet cycles
PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#000000"]
FIGURES = Path(__file__).parent / "figures"
MEDIANS = ranking_cells.pixel_medians(PIXELS)
def profile(name, spread=SPREAD, deviation=DEVIATION, medians=MEDIANS, candidates=CANDIDATES):
    """Ranking shares from margin's polygon integrals, interpolated to requested medians."""
    model = Model(name, deviation, spread if name == "beta" else None, PIXELS)
    rankings, shares = ranking_shares(candidates, model)
    shares = ranking_cells.interpolate_to(shares, model.medians, medians, model.transform, model.split)
    return rankings, shares


def pairwise_preferences(rankings, probs):
    """d[..., c, e] = share ranking c above e from a weighted ranking profile."""
    positions = np.argsort(rankings, axis=1)
    prefers = positions[:, :, None] < positions[:, None, :]
    values = probs @ prefers.reshape(len(rankings), -1).astype(probs.dtype)
    return values.reshape(*probs.shape[:2], rankings.shape[1], rankings.shape[1])


def profile_winners(method, rankings, probs):
    """Evaluate the margin implementation on a complete ranking profile."""
    first = probs @ np.eye(rankings.shape[1], dtype=probs.dtype)[rankings[:, 0]]
    pairwise = pairwise_preferences(rankings, probs)
    return BUILD_METHODS[method].evaluate(Voters(first, pairwise, rankings, probs))[0]


def _draw_diagram(ax, method: str | Winner, candidates, model: Model | None, size: int,
                  palette=PALETTE, alpha=1.0):
    """Draw margin-traced win regions with this figure's candidate palette."""
    for region in regions(method, candidates, model, size):
        color = "#000000" if region["winner"] == CYCLE else palette[region["winner"]]
        for polygon in region["polygons"]:
            rings = [MplPath(np.reshape(ring, (-1, 2)), closed=True) for ring in polygon]
            path = MplPath.make_compound_path(*rings)
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor=color, alpha=alpha, lw=0.2))


def show(ax, method: str | Winner, model: Model | None, title, alpha=1.0, *,
         candidates=CANDIDATES, palette=PALETTE, names=NAMES, size=FINAL_GRID):
    _draw_diagram(ax, method, candidates, model, size, palette, alpha)
    ax.scatter(*candidates.T, c=palette[:len(candidates)], s=45, edgecolors="k", linewidths=1, zorder=3)
    for name, (x, y) in zip(names, candidates):
        ax.annotate(name, (x + 0.015, y + 0.015), weight="bold", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)


def _save_figure(fig, name, dpi=150):
    """Write the document figure as a raster PNG."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi)


def first_choice_shares(rankings, probs, alive):
    """Share of voters whose first choice among `alive` is each candidate."""
    first = np.array([next(c for c in r if c in alive) for r in rankings])
    return {c: probs[..., first == c].sum(axis=-1) for c in alive}


def beta_marginal(median, spread=SPREAD):
    """Frozen Beta distribution of one coordinate with the given median."""
    (a, b), = ranking_cells.beta_params_at([median], DEVIATION, spread)
    return beta_dist(a, b)


def _ties():
    """Pixels whose centre is equidistant (to rounding) from its two nearest candidates."""
    centres = np.stack(np.meshgrid(MEDIANS, MEDIANS, indexing="ij"), axis=-1)
    dist = np.sort(np.linalg.norm(centres[..., None, :] - CANDIDATES, axis=-1), axis=-1)
    return dist[..., 1] - dist[..., 0] < 1e-12

# ---------------------------------------------------------------- spread rules

def spread_shapes():
    """Beta marginals towards a wall under each spread rule."""
    a0 = ranking_cells.centre_shape(DEVIATION)
    print(f"spread rules, deviation {DEVIATION}: a0 {a0:.3f}, "
          f"centre RMS {0.5 / np.sqrt(2 * a0 + 1):.3f}, P(X<0.1) {betainc(a0, a0, 0.1):.3f}")
    for spread in RULES:
        for m in (0.5, 0.7, 0.9, 0.98):
            dist = beta_marginal(m, spread)
            a, b = dist.args
            mean_abs = a / (a + b) * (1 - 2 * betainc(a + 1, b, m))  # E|X - m|, median m
            rms = np.sqrt(dist.var() + (dist.mean() - m) ** 2)
            print(f"  {spread:9s} median {m}: a {a:.3f} b {b:.3f} a+b {a + b:.3f} "
                  f"mean {dist.mean():.3f} E|X-m| {mean_abs:.3f} RMS {rms:.3f} "
                  f"P(X<0.1) {dist.cdf(0.1):.3f} P(X>0.9) {dist.sf(0.9):.3f}")


def spread_densities():
    """Density of one coordinate of a pixel's voters under each rule, medians towards a wall."""
    medians = (0.5, 0.7, 0.9, 0.98)
    x = np.linspace(0.0005, 0.9995, 2000)
    fig, axes = plt.subplots(1, len(medians), figsize=(12, 3.1), sharey=True)
    for ax, m in zip(axes, medians):
        ax.axvline(m, color="0.6", lw=0.8)
        for spread in RULES:
            ax.plot(x, beta_marginal(m, spread).pdf(x), lw=1.8, label=spread, **RULE_STYLE[spread])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 3)
        ax.set_title(f"median {m}", fontsize=10)
        ax.set_xlabel("x", fontsize=9)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("density", fontsize=9)
    axes[-1].legend(fontsize=8, frameon=False, loc="upper center")
    fig.tight_layout()
    _save_figure(fig, "spread_densities")
    plt.close(fig)


def cycle_counts():
    """Share of pixels (without ties) with a cycle or with Schulze away from Voronoi."""
    tie = _ties()
    nearest = _voronoi_at_medians(CANDIDATES, PIXELS)[1:-1, 1:-1]
    print(f"pixels on a bisector (ties): {tie.sum()} of {tie.size}")
    for deviation in (0.2, DEVIATION):
        models = [("normal", "normal", None)] + [(f"beta {s}", "beta", s) for s in RULES]
        for label, distribution, spread in models:
            rankings, probs = profile(distribution, spread or SPREAD, deviation)
            sch = profile_winners("schulze", rankings, probs)
            cyc = profile_winners("condorcet", rankings, probs)
            print(f"  deviation {deviation} {label:14s}: cycles {np.sum((cyc == CYCLE) & ~tie):5d} "
                  f"({np.sum((cyc == CYCLE) & ~tie) / np.sum(~tie):.2%}), Schulze != Voronoi "
                  f"{np.sum((sch != nearest) & ~tie):5d} ({np.sum((sch != nearest) & ~tie) / np.sum(~tie):.1%}), "
                  f"area of D {np.mean(sch == D):.3f} (Voronoi {np.mean(nearest == D):.3f})")


def spread_rules():
    """FPTP, IRV and Condorcet winner for each spread rule, default candidates."""
    fig, axes = plt.subplots(len(RULES), 3, figsize=(10, 3.4 * len(RULES)))
    for row, spread in enumerate(RULES):
        for col, (label, method) in enumerate([
                ("FPTP", "fptp"), ("IRV", "irv"), ("Condorcet winner", "condorcet")]):
            show(axes[row, col], method, Model("beta", DEVIATION, spread), f"{spread}: {label}")
    fig.tight_layout()
    _save_figure(fig, "spread_rules", dpi=130)
    plt.close(fig)


def large_powers():
    """Spread powers p above 4: the spread of the voters changes from pixel to pixel, FPTP
    draws the lines x = 1/2 and y = 1/2, and fewer cycles come from narrower voters."""
    print("standard deviation of the voters along one axis, D = 0.2, by median")
    medians = np.array([0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 0.98])
    for power in (1.0, 2.0, 4.0, 16.0, 64.0):
        a, b = ranking_cells.beta_params_at(medians, 0.2, power).T
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        print(f"  p = {power:g}: " + ", ".join(f"{m}: {v:.3f}" for m, v in zip(medians, sd)))
    print("pixels without a Condorcet winner, candidates A-E, 200 x 200")
    for deviation, power in ((0.2, 2.0), (0.2, 4.0), (0.2, 16.0), (0.2, 64.0), (0.15, 2.0), (0.1, 2.0)):
        winner = winners("condorcet", CANDIDATES, Model("beta", deviation, power), 200)[1][1:-1, 1:-1]
        print(f"  D = {deviation}, p = {power:g}: {(winner == CYCLE).mean():.2%}")
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.2))
    for row, power in enumerate((2.0, 64.0)):
        for col, shift in enumerate((0.0, 0.1)):
            ax = axes[row, col]
            show(ax, "fptp", Model("beta", 0.2, power), f"FPTP, p = {power:g}, candidates moved by {shift}",
                 candidates=CANDIDATES + shift)
            for line in (ax.axvline, ax.axhline):
                line(0.5, color="k", linestyle="--", linewidth=0.8)
            ax.set_aspect("equal")
    fig.tight_layout()
    _save_figure(fig, "large_power", dpi=110)
    plt.close(fig)


def irv_round():
    """Beta IRV with the round 3 ties among A, D, E, under the legacy and the default rule."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    x, y = np.meshgrid(MEDIANS, MEDIANS, indexing="ij")
    t = np.linspace(0, 1, 50)
    i = int(0.55 * PIXELS)
    for ax, spread in zip(axes, ("mean_abs", SPREAD)):
        rankings, probs = profile("beta", spread)
        shares = first_choice_shares(rankings, probs, (A, D, E))
        winners = profile_winners("irv", rankings, probs)
        show(ax, "irv", Model("beta", DEVIATION, spread),
             f"{spread}: IRV and the round 3 ties among A, D, E", alpha=0.55)
        for (p, q), color, style in [((A, D), "red", "-"), ((D, E), "black", "--"), ((A, E), "purple", ":")]:
            ax.contour(x, y, shares[p] - shares[q], levels=[0], colors=color, linestyles=style, linewidths=2)
            ax.plot([], [], color=color, linestyle=style, label=f"{NAMES[p]} = {NAMES[q]}")
        ax.plot(t, 0.425 + (t - 0.55) * 2 / 3, color="gray", lw=1, label="bisectors D|A, D|E")
        ax.plot(t, t + 0.2, color="gray", lw=1)
        ax.legend(loc="lower right", fontsize=8)

        print(f"{spread}: column x = {MEDIANS[i]:.3f}, round 3 shares among A, D, E")
        for yy in np.arange(0.62, 1.0, 0.06):
            j = min(int(yy * PIXELS), PIXELS - 1)
            print(f"  y = {MEDIANS[j]:.3f}: winner {NAMES[winners[i, j]]}  "
                  + "  ".join(f"{NAMES[c]} {shares[c][i, j]:.3f}" for c in (A, D, E))
                  + f"  P(Y<0.2) = {beta_marginal(MEDIANS[j], spread).cdf(0.2):.3f}")
    fig.tight_layout()
    _save_figure(fig, "irv_round")
    plt.close(fig)

# ---------------------------------------------------------------- Beta versus normal

def beta_shapes():
    print(f"Beta marginals ({SPREAD}), deviation {DEVIATION}")
    for m in (0.5, 0.7, 0.9, 0.98):
        dist = beta_marginal(m)
        a, b = dist.args
        print(f"  median {m}: a {a:.3f} b {b:.3f} mean {dist.mean():.3f} "
              f"P(X<0.1) {dist.cdf(0.1):.3f} P(X>0.9) {dist.sf(0.9):.3f}")


def compare(profiles):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.9))
    methods = [("IRV", "irv"), ("Schulze", "schulze"), ("Condorcet winner", "condorcet")]
    for row, name in enumerate(profiles):
        for col, (label, method) in enumerate(methods):
            show(axes[row, col], method,
                 Model(name, DEVIATION, SPREAD if name == "beta" else None), f"{name}: {label}")
    fig.tight_layout()
    _save_figure(fig, "compare")
    plt.close(fig)


def pull_example(samples=4_000_000, seed=0):
    """Share preferring A to D at pixels on A's side of their bisector."""
    rng = np.random.default_rng(seed)
    n = CANDIDATES[A] - CANDIDATES[D]
    offset = (CANDIDATES[A] @ CANDIDATES[A] - CANDIDATES[D] @ CANDIDATES[D]) / 2
    sigma = normal.sigma_from_deviation(DEVIATION)
    print(f"pull towards the centre ({SPREAD})")
    for pixel in [(0.95, 0.55), (0.9, 0.6), (0.8, 0.45)]:
        bx, by = beta_marginal(pixel[0]), beta_marginal(pixel[1])
        x, y = bx.rvs(samples, random_state=rng), by.rvs(samples, random_state=rng)
        share = np.mean(n[0] * x + n[1] * y > offset)
        dist = (n @ pixel - offset) / np.linalg.norm(n)
        print(f"  pixel {pixel}: distance {dist:+.3f}, Beta share {share:.3f}, "
              f"normal share {ndtr(dist / sigma):.3f}, Beta mean ({bx.mean():.3f}, {by.mean():.3f})")


def _triangle(centre, radius, turn):
    """Three candidates on a circle of `radius` around `centre`, the first at `turn` + 90 degrees."""
    angles = np.radians(turn + np.array([90.0, 210.0, 330.0]))
    return np.asarray(centre) + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def voronoi_slivers(size=300):
    """Where a Condorcet winner is not the candidate nearest to the pixel: how much the
    majority wins by there, by the distance from a wall and the slant of the bisector;
    the majorities in the cycles; and cycles against the distance from the centre."""
    n, eye = len(CANDIDATES), np.eye(len(CANDIDATES), dtype=bool)
    for model in (Model("beta", 0.2, SPREAD), Model("beta", DEVIATION, SPREAD), Model("normal", 0.2)):
        m = grid(size, model.pixels)[1][1:-1]
        d = voters_at(frozenset({PAIRWISE}), CANDIDATES, model, size).pairwise[1:-1, 1:-1].astype(np.float64)
        beats = ((d > 0.5) | eye).all(-1)
        has, winner = beats.any(-1), beats.argmax(-1)
        # left out: pixels whose centre lies exactly on a Voronoi border, where the two nearest tie
        centres = np.stack(np.meshgrid(m, m, indexing="ij"), -1)
        tie = nearest(CANDIDATES, centres)[1] < 1e-12
        has &= ~tie
        lead = np.where(eye, 1, d)[np.arange(size)[:, None], np.arange(size)[None, :], winner].min(-1) - 0.5
        minimax = np.swapaxes(d, -1, -2).max(-1).min(-1)
        cycle = ~has & ~tie
        print(f"{model.distribution} D = {model.deviation} ({tie.sum()} pixels on a bisector left out): the Condorcet "
              f"winner leads its closest rival by a median of {np.median(lead[has]):.1%}; no Condorcet winner on "
              f"{cycle.mean():.2%} of the pixels, the strongest majority there "
              f"{minimax[cycle].max() if cycle.any() else 0.5:.2%}")
        points = {"medians along the axes": np.stack(np.meshgrid(m, m, indexing="ij"), -1)}
        if model.distribution == "beta":
            points["geometric medians"] = geometric_medians(model, m)
        for name, p in points.items():
            near = np.linalg.norm(p[..., None, :] - CANDIDATES, axis=-1).argmin(-1)
            off = has & (winner != near)
            ahead = d[np.arange(size)[:, None], np.arange(size)[None, :], winner, near] - 0.5
            print(f"  drawn at the {name}: the Condorcet winner is not the nearest on {off.mean():.1%} of the "
                  f"pixels, ahead of the nearest by a median of {np.median(ahead[off]) if off.any() else 0:.2%} "
                  f"(largest {ahead[off].max() if off.any() else 0:.2%})")
        if model.distribution != "beta" or model.deviation != 0.2:
            continue
        p = points["medians along the axes"]
        near = np.linalg.norm(p[..., None, :] - CANDIDATES, axis=-1).argmin(-1)
        off = has & (winner != near)
        ahead = d[np.arange(size)[:, None], np.arange(size)[None, :], winner, near] - 0.5
        wall = np.minimum(p, 1 - p).min(-1)
        for low, high in ((0, 0.05), (0.05, 0.15), (0.15, 0.5)):
            band = off & (wall >= low) & (wall < high)
            print(f"    {low:.2f} to {high:.2f} from a wall: ahead by a median of {np.median(ahead[band]):.2%}, "
                  f"largest {ahead[band].max():.2%}")
        for c, e in sorted({(int(c), int(e)) for c, e in zip(winner[off], near[off])}):
            pair = off & (winner == c) & (near == e)
            v = CANDIDATES[e] - CANDIDATES[c]
            slant = np.degrees(np.arctan2(abs(v[1]), abs(v[0])))
            print(f"    {NAMES[c]} wins where {NAMES[e]} is nearest: {pair.sum()} pixels, bisector "
                  f"{min(slant, 90 - slant):.0f} degrees from an axis, largest lead {ahead[pair].max():.2%}")
        print(f"    D gains {(off & (winner == D)).sum() / off.sum():.0%} of these pixels")
    print("pixels without a Condorcet winner (of 300 x 300) for three candidates on a circle of radius 0.15, "
          "most of four turns, by the distance of its centre from the centre of the square along the diagonal")
    for deviation in (0.2, DEVIATION):
        model = Model("beta", deviation, SPREAD)
        row = [max((winners("condorcet", _triangle(0.5 + shift, 0.15, turn), model, 300)[1][1:-1, 1:-1]
                    == CYCLE).sum() for turn in (0, 30, 60, 90)) for shift in np.arange(6) * 0.05]
        print(f"  D = {deviation}: " + ", ".join(f"{np.sqrt(2) * 0.05 * k:.2f}: {c}" for k, c in enumerate(row)))


def fptp_edge(profiles):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, name in zip(axes, profiles):
        show(ax, "fptp", Model(name, DEVIATION, SPREAD if name == "beta" else None),
             f"{name}: FPTP")
    fig.tight_layout()
    _save_figure(fig, "fptp_edge")
    plt.close(fig)

    models = [("normal", "normal", None, DEVIATION)]
    models += [(f"beta {s}", "beta", s, DEVIATION) for s in RULES]
    models.append((f"beta {SPREAD}, deviation 0.2", "beta", SPREAD, 0.2))
    for label, distribution, spread, deviation in models:
        rankings, probs = profile(distribution, spread or SPREAD, deviation)
        winners = profile_winners("fptp", rankings, probs)
        print(f"{label}: FPTP borders of B near the left edge")
        for x in (0.2, 0.08, 0.03, 0.005):
            col = winners[int(x * PIXELS)]
            be = [round(MEDIANS[j], 3) for j in range(PIXELS - 1) if {col[j], col[j + 1]} == {B, E}]
            cb = [round(MEDIANS[j], 3) for j in range(PIXELS - 1) if {col[j], col[j + 1]} == {C, B}]
            extra = ""
            if label.startswith("beta") and "deviation" not in label:
                extra = f"  P(X<0.02) = {beta_marginal(x, label.split()[1]).cdf(0.02):.3f}"
            print(f"  x = {x}: B|E at y {be}, C|B at y {cb}{extra}")

# ---------------------------------------------------------------- blurred cells

# the seven candidates of the FPTP example (B removed, three added on the left)
SEVEN = np.array([(0.6, 0.35), (0.35, 0.3), (0.5, 0.5), (0.3, 0.7),
                  (0.15, 0.31), (0.07, 0.45), (0.04, 0.62)])
SEVEN_PALETTE = ["#4e79a7", "#76b7b2", "#e15759", "#b07aa1", "#59a14f", "#edc948", "#f28e2b"]


def voronoi_lines(ax, candidates, **style):
    """Borders of the Voronoi cells, drawn as contours."""
    t = np.linspace(0, 1, 800)
    x, y = np.meshgrid(t, t, indexing="ij")
    nearest = np.linalg.norm(np.stack([x, y], -1)[..., None, :] - candidates, axis=-1).argmin(-1)
    for c in range(len(candidates)):
        ax.contour(x, y, (nearest == c).astype(float), levels=[0.5], **style)


def blur_corner():
    """Three candidates whose cells meet at (1/2, 1/2) with angles 90, 135, 135 degrees.
    The 90 degree cell is the quadrant {x < 1/2, y < 1/2}, whose share is exactly
    Phi((1/2 - x) / sigma) Phi((1/2 - y) / sigma)."""
    deviation = 0.2
    sigma = normal.sigma_from_deviation(deviation)
    a = 0.3
    three = np.array([(0.5 - a / 2, 0.5 - a / 2), (0.5 + a / 2, 0.5 - a / 2), (0.5 - a / 2, 0.5 + a / 2)])
    colors = ["#4e79a7", "#e15759", "#59a14f"]
    pixels = 200
    m = ranking_cells.pixel_medians(pixels)
    rankings, probs = profile("normal", deviation=deviation, medians=m, candidates=three)
    x, y = np.meshgrid(m, m, indexing="ij")
    quadrant = ndtr((0.5 - x) / sigma) * ndtr((0.5 - y) / sigma)
    shares = {c: probs[..., rankings[:, 0] == c].sum(-1) for c in range(3)}
    print(f"blur_corner: sigma {sigma:.4f}; max |quadrant formula - exact share| "
          f"{abs(quadrant - shares[0]).max():.1e}; at the vertex shares "
          f"{[round(float(np.interp(0.5, m, shares[c][:, np.searchsorted(m, 0.5)])), 3) for c in range(3)]}; "
          f"Phi^-1(1/sqrt 2) = {ndtri(2 ** -0.5):.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    ax = axes[0]
    ax.imshow((x < 0.5) & (y < 0.5), cmap="Greys", origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=1.6)
    ax.set_title("cell of the first candidate (quadrant)", fontsize=10)
    ax = axes[1]
    ax.imshow(quadrant.T, cmap="Greys", origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=1.6)
    cs = ax.contour(x, y, quadrant, levels=[0.25, 0.375, 0.5, 0.75], colors="#4e79a7", linewidths=1.2)
    ax.clabel(cs, fontsize=7)
    ax.plot([0.5, 0.5, 0], [0, 0.5, 0.5], color="k", lw=0.8, ls="--")
    ax.set_title(r"its share: blurred, $\Phi(\frac{1/2-x}{\sigma})\Phi(\frac{1/2-y}{\sigma})$", fontsize=10)
    ax = axes[2]
    _draw_diagram(ax, "fptp", three, Model("normal", deviation), 320, colors)
    voronoi_lines(ax, three, colors="k", linewidths=0.8, linestyles="--")
    ax.scatter(*three.T, c=colors, s=45, edgecolors="k", zorder=3)
    ax.set_title(f"normal FPTP, $\\sigma$ = {sigma:.2f} (dashed: Voronoi)", fontsize=10)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    _save_figure(fig, "blur_corner")
    plt.close(fig)


def seven_fptp():
    """FPTP for seven candidates: Voronoi, normal with a small and a large blur, Beta."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    panels = [("Voronoi (no blur)", None, None), ("normal, D = 0.1", "normal", 0.1),
              ("normal, D = 0.3", "normal", 0.3),
              (f"Beta ({SPREAD}), D = 0.3", "beta", 0.3)]
    for ax, (title, distribution, deviation) in zip(axes, panels):
        diagram_model = (None if distribution is None else
                         Model(distribution, deviation, SPREAD if distribution == "beta" else None))
        method = "voronoi" if distribution is None else "fptp"
        _draw_diagram(ax, method, SEVEN, diagram_model, 320, SEVEN_PALETTE)
        ax.scatter(*SEVEN.T, c=SEVEN_PALETTE, s=40, edgecolors="k", zorder=3)
        voronoi_lines(ax, SEVEN, colors="k", linewidths=0.6, linestyles="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    _save_figure(fig, "seven_fptp")
    plt.close(fig)


def sample_voters(model, pixel, n, rng):
    """n voters of the pixel with the given median (Beta) or mean (normal)."""
    if model == "normal":
        return rng.normal(pixel, normal.sigma_from_deviation(DEVIATION), (n, 2))
    return np.column_stack([beta_marginal(m).rvs(n, random_state=rng) for m in pixel])


def voters(ax, points, choice, palette, pixel, title):
    order = np.random.default_rng(0).permutation(len(points))  # no colour drawn on top
    ax.scatter(*points[order].T, c=np.asarray(palette)[choice[order]], s=1.5, linewidths=0)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1))
    ax.scatter(*pixel, marker="+", s=150, c="k", zorder=4, linewidths=2)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, 1.35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def voters_wall(n=6000):
    """Voters of pixels approaching the left wall, coloured by first choice (FPTP)."""
    rng = np.random.default_rng(2)
    xs = (0.2, 0.08, 0.02)
    fig, axes = plt.subplots(2, len(xs), figsize=(3.1 * len(xs), 7.0))
    for row, name in enumerate(("beta", "normal")):
        for ax, x in zip(axes[row], xs):
            pixel = (x, 0.4)
            points = sample_voters(name, pixel, 200_000, rng)
            choice = np.linalg.norm(points[:, None] - CANDIDATES, axis=-1).argmin(axis=1)
            share = "  ".join(f"{NAMES[c]} {np.mean(choice == c):.2f}" for c in (B, C, E))
            voters(ax, points[:n], choice[:n], PALETTE, pixel, f"{name} ({x}, 0.4)\n{share}")
            voronoi_lines(ax, CANDIDATES, colors="k", linewidths=0.6)
            ax.scatter(*CANDIDATES.T, c=PALETTE[:5], s=40, edgecolors="k", zorder=3)
    fig.tight_layout()
    _save_figure(fig, "voters_wall")
    plt.close(fig)

# ---------------------------------------------------------------- shapes of win regions

EIGHT = np.ones((3, 3), bool)  # 8-neighbour pixels count as connected


def pieces(mask, minsize=1):
    """Sizes of the 8-connected pieces of a pixel mask, largest first."""
    labels, n = ndimage.label(mask, structure=EIGHT)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return sorted((int(s) for s in sizes if s >= minsize), reverse=True), labels


def concave_pixels(mask, margin=3):
    """Pixels inside the convex hull of the region, not in it, and more than `margin`
    pixels away from it. For a convex region pixelation leaves only pixels within about
    one pixel of it, so any such pixel shows that the region is not convex."""
    points = np.argwhere(mask)
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return 0
    hull = MplPath(points[ConvexHull(points).vertices])
    inside = hull.contains_points(np.argwhere(np.ones_like(mask))).reshape(mask.shape)
    return int(np.sum(inside & (ndimage.distance_transform_edt(~mask) > margin)))


def spans(labels, k, medians):
    where = np.argwhere(labels == k)
    lo, hi = medians[where.min(axis=0)], medians[where.max(axis=0)]
    return f"x {lo[0]:.3f}-{hi[0]:.3f}, y {lo[1]:.3f}-{hi[1]:.3f}"


# three candidates on a line: IRV squeezes the middle one out
LINE = np.array([(0.2, 0.5), (0.5, 0.5), (0.8, 0.5)])
LINE_NAMES = "LMR"
LINE_PALETTE = ["#4e79a7", "#e15759", "#59a14f"]


def collinear():
    """FPTP and IRV for three collinear candidates, normal voters (centre squeeze)."""
    deviation, pixels = 0.3, 300
    m = ranking_cells.pixel_medians(pixels)
    rankings, probs = profile("normal", deviation=deviation, medians=m, candidates=LINE)
    row = pixels // 2
    shares = {c: probs[:, row, rankings[:, 0] == c].sum(-1) for c in range(3)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax, (label, method_name) in zip(axes, (("FPTP", "fptp"), ("IRV", "irv"))):
        winners = profile_winners(method_name, rankings, probs)
        _draw_diagram(ax, method_name, LINE, Model("normal", deviation), 320, LINE_PALETTE)
        ax.scatter(*LINE.T, c=LINE_PALETTE, s=45, edgecolors="k", zorder=3)
        voronoi_lines(ax, LINE, colors="k", linewidths=0.8, linestyles="--")
        for name, (x, y) in zip(LINE_NAMES, LINE):
            ax.annotate(name, (x + 0.015, y + 0.03), weight="bold", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"normal {label}, D = {deviation} (dashed: Voronoi)", fontsize=10)
        line = winners[:, row]
        runs = [(m[i], m[j - 1], LINE_NAMES[line[i]]) for i, j in
                zip(np.r_[0, np.flatnonzero(np.diff(line)) + 1], np.r_[np.flatnonzero(np.diff(line)) + 1, pixels])]
        print(f"collinear {label}: " + ", ".join(f"{w} on x {a:.3f}-{b:.3f}" for a, b, w in runs))
    ax = axes[2]
    for c, style in zip(range(3), ("-", "--", ":")):
        ax.plot(m, shares[c], color=LINE_PALETTE[c], linestyle=style, lw=2, label=f"$s_{LINE_NAMES[c]}$")
    squeezed = profile_winners("irv", rankings, probs)[:, row] == 1
    ax.fill_between(m, 0, 1, where=squeezed, color=LINE_PALETTE[1], alpha=0.12, lw=0,
                    label="M wins IRV")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("pixel median x (any y)", fontsize=9)
    ax.set_title("first-choice shares", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower center", ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save_figure(fig, "collinear")
    plt.close(fig)
    for x in (0.4, 0.5):
        i = np.argmin(abs(m - x))
        print(f"  x = {m[i]:.3f}: " + "  ".join(f"{LINE_NAMES[c]} {shares[c][i]:.3f}" for c in range(3)))


# A in a thin strip between N and S; NW, NE, SW, SE take the voters far above and below
SPLIT = np.array([(0.5, 0.5), (0.5, 0.6), (0.5, 0.4), (0.3, 0.95), (0.7, 0.95), (0.3, 0.05), (0.7, 0.05)])
SPLIT_NAMES = ["A", "N", "S", "NW", "NE", "SW", "SE"]
SPLIT_PALETTE = ["#e15759", "#4e79a7", "#59a14f", "#9cb9d6", "#76b7b2", "#b3d6ad", "#edc948"]


def disconnected_fptp():
    """FPTP region of A in two pieces, normal and Beta voters, D = 0.12."""
    deviation, pixels = 0.12, 401  # odd: the middle median is exactly x = 1/2
    m = ranking_cells.pixel_medians(pixels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, (name, distribution) in zip(axes, (("normal", "normal"), (f"Beta ({SPREAD})", "beta"))):
        rankings, probs = profile(distribution, SPREAD, deviation, m, SPLIT)
        winners = profile_winners("fptp", rankings, probs)
        sizes, labels = pieces(winners == 0)
        print(f"split {name}: FPTP region of A in {len(sizes)} pieces {sizes}: "
              + "; ".join(spans(labels, k, m) for k in range(1, len(sizes) + 1)))
        # the whole pixel column x = 1/2
        i = pixels // 2
        column = np.stack([probs[i][:, rankings[:, 0] == c].sum(-1) for c in range(len(SPLIT))])
        lead = column[0] - column[1:].max(axis=0)
        print(f"  column x = {m[i]}: A's largest lead over the best rival {lead.max():+.4f} "
              f"(y = {m[lead.argmax()]:.3f}); at A's own position A {column[0, i]:.3f}, "
              f"best rival {SPLIT_NAMES[1 + column[1:, i].argmax()]} {column[1:, i].max():.3f}")
        diagram_model = Model(distribution, deviation, SPREAD if distribution == "beta" else None)
        _draw_diagram(ax, "fptp", SPLIT, diagram_model, 320, SPLIT_PALETTE)
        ax.scatter(*SPLIT.T, c=SPLIT_PALETTE, s=40, edgecolors="k", zorder=3)
        voronoi_lines(ax, SPLIT, colors="k", linewidths=0.6, linestyles="--")
        ax.axvline(0.5, color="k", lw=0.8, ls=":")
        for label, (x, y) in zip(SPLIT_NAMES, SPLIT):
            ax.annotate(label, (x + 0.015, y + 0.015), weight="bold", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{name} FPTP, D = {deviation}", fontsize=10)
    fig.tight_layout()
    _save_figure(fig, "disconnected_fptp")
    plt.close(fig)


# c_1, ..., c_4 of the Schulze example
NOTCH = np.array([(0.457, 0.407), (0.254, 0.289), (0.334, 0.641), (0.235, 0.464)])
NOTCH_SEGMENT = np.array([(0.351, 0.519), (0.314, 0.342)])


def schulze_notch():
    """Beta Schulze region of c_1 that is not convex, and the cycle pockets behind it."""
    deviation, pixels = 0.3, PIXELS
    rankings, probs = profile("beta", SPREAD, deviation, candidates=NOTCH)
    sch, cyc = profile_winners("schulze", rankings, probs), profile_winners("condorcet", rankings, probs)
    pairwise = pairwise_preferences(rankings, probs)
    print(f"notch: concave pixels of c_1's Schulze region {concave_pixels(sch == 0)}, "
          f"cycle pixels {np.sum(cyc == CYCLE)}")
    # exact values along the segment
    t = np.linspace(0, 1, 11)
    points = NOTCH_SEGMENT[0] + t[:, None] * (NOTCH_SEGMENT[1] - NOTCH_SEGMENT[0])
    medians = np.unique(points.round(6))
    r, p = profile("beta", SPREAD, deviation, medians, NOTCH)
    s, c, d = (profile_winners("schulze", r, p), profile_winners("condorcet", r, p),
               pairwise_preferences(r, p))
    for tt, (x, y) in zip(t, points):
        i, j = np.searchsorted(medians, round(x, 6)), np.searchsorted(medians, round(y, 6))
        dd = d[i, j]
        defeats = ", ".join(f"c_{u + 1}>c_{v + 1} {dd[u, v]:.3f}" for u in range(4) for v in range(4)
                            if dd[u, v] > 0.5)
        print(f"  t = {tt:.1f} ({x:.3f}, {y:.3f}): Schulze c_{s[i, j] + 1}, Condorcet "
              f"{'cycle' if c[i, j] == CYCLE else f'c_{c[i, j] + 1}'}; {defeats}")

    x, y = np.meshgrid(MEDIANS, MEDIANS, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    for ax, method, title in ((axes[0], "schulze", f"Beta ({SPREAD}) Schulze, D = {deviation}"),
                              (axes[1], "condorcet", "Condorcet winner (black: cycle), detail")):
        _draw_diagram(ax, method, NOTCH, Model("beta", deviation, SPREAD), 320)
        ax.scatter(*NOTCH.T, c=PALETTE[:4], s=45, edgecolors="k", zorder=3)
        for k, (cx, cy) in enumerate(NOTCH):
            ax.annotate(f"$c_{k + 1}$", (cx + 0.012, cy + 0.012), weight="bold", fontsize=10)
        ax.set_title(title, fontsize=10)
    axes[0].plot(*NOTCH_SEGMENT.T, color="k", lw=1.5, marker="o", ms=4)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    ax = axes[1]
    ax.contour(x, y, (sch == 0).astype(float), levels=[0.5], colors="white", linewidths=2)
    ax.contour(x, y, pairwise[..., 0, 3] - 0.5, levels=[0], colors="#edc948", linewidths=1.5, linestyles="--")
    ax.scatter(*NOTCH_SEGMENT.T, c="white", edgecolors="k", s=30, zorder=4)
    ax.plot([], [], color="white", lw=2, label="border of $c_1$'s Schulze region")
    ax.plot([], [], color="#edc948", lw=1.5, ls="--", label="$c_1$ and $c_4$ tie head to head")
    ax.scatter([], [], c="white", edgecolors="k", s=30, label="ends of the segment")
    ax.legend(fontsize=8, loc="lower right", facecolor="0.85")
    ax.set_xlim(0.2, 0.45)
    ax.set_ylim(0.28, 0.58)
    fig.tight_layout()
    _save_figure(fig, "schulze_notch")
    plt.close(fig)


def stochastic_order():
    """Is P(X <= t) non-increasing in the median for every t? Largest violation for medians
    that a 400-pixel grid reaches."""
    m = np.linspace(0.5, 1 - 1 / 800, 8000)
    t = np.linspace(0.001, 0.999, 999)
    for spread in RULES:
        for deviation in (0.2, 0.3):
            ab = ranking_cells.beta_params_at(m, deviation, spread)
            F = betainc(ab[:, :1], ab[:, 1:], t)
            later_max = np.maximum.accumulate(F[::-1], axis=0)[::-1]   # max of F over larger medians
            gain = later_max - F
            start = m[1:][(np.diff(F, axis=0) > 1e-12).any(axis=1)].min()  # first local rise
            print(f"stochastic order, {spread:8s} D = {deviation}: P(X <= t) grows with the median "
                  f"from median {start:.3f} on, by at most {gain.max():.3f}")

# ---------------------------------------------------------------- web UI: margins and polygons

# the web UI's defaults: Beta voters, the default rule, its deviation
UI_MODEL = Model("beta", UI_DEVIATION, SPREAD)
# the medians of the margin examples: at candidate D, and in a pocket of Condorcet cycles
MARGIN_POINTS = {"m_1": (0.5, 0.5), "m_2": (0.32, 0.545)}
# the part of the square around B's holes in the polygon example
HOLE_WINDOW = ((0.225, 0.365), (0.365, 0.49))


def _signed_area(ring):
    x, y = np.reshape(ring, (-1, 2)).T
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def margin_example():
    """Shares, winner and margin of every method (margin/regions.py MARGINS) at
    MARGIN_POINTS."""
    for label, point in MARGIN_POINTS.items():
        rankings, profile_probs = profile(
            "beta", SPREAD, UI_DEVIATION, np.asarray(point), CANDIDATES)
        probs = profile_probs[0, 1]
        first = np.array([probs[rankings[:, 0] == c].sum() for c in range(5)])
        d = pairwise_preferences(rankings, probs[None, None])[0, 0]
        print(f"margins at {label} = {point} (Beta {SPREAD}, D = {UI_DEVIATION})")
        print("  first choices " + "  ".join(f"{n} {s:.4f}" for n, s in zip(NAMES, first)))
        print("  Borda scores  " + "  ".join(f"{n} {s:.4f}" for n, s in zip(NAMES, d.sum(-1))))
        for i in range(5):
            print(f"  pi_{NAMES[i]}. " + "  ".join(f"{d[i, j]:.4f}" for j in range(5)))
        # IRV round by round, as voting.irv_rounds
        alive = list(range(5))
        while len(alive) > 1:
            tally = first_choice_shares(rankings, probs, alive)
            low, second = sorted(alive, key=lambda c: tally[c])[:2]
            print("  IRV round " + "  ".join(f"{NAMES[c]} {tally[c]:.4f}" for c in alive)
                  + f": {NAMES[low]} out, gap to {NAMES[second]} {tally[second] - tally[low]:.4f}")
            alive.remove(low)
        # Baldwin and Nanson round by round: Borda scores among the remaining, sums of d
        for rule, below_mean in (("Baldwin", False), ("Nanson", True)):
            alive = list(range(5))
            while len(alive) > 1:
                score = {c: sum(d[c, e] for e in alive if e != c) for c in alive}
                mean = sum(score.values()) / len(alive)
                out = [c for c in alive if score[c] <= mean] if below_mean else [min(alive, key=score.get)]
                gap = (min(abs(s - mean) for s in score.values()) if below_mean
                       else sorted(score.values())[1] - score[out[0]])
                print(f"  {rule} round " + "  ".join(f"{NAMES[c]} {score[c]:.4f}" for c in alive)
                      + (f" (mean {mean:.4f})" if below_mean else "")
                      + f": {', '.join(NAMES[c] for c in out)} out, gap {gap:.4f}")
                alive = [c for c in alive if c not in out] or alive[:1]
        lead = d - d.T
        print("  narrowest head-to-head result " + "  ".join(
            f"{NAMES[i]} {np.delete(lead[i], i).min():+.4f}" for i in range(5)))
        # Schulze path strengths from the margins d - d^T (build.blocks.StrongestPaths)
        p = np.maximum(lead, 0.0)
        for k in range(5):
            p = np.maximum(p, np.minimum(p[:, k, None], p[None, k, :]))
        print("  Schulze links " + "  ".join(f"{NAMES[i]}>{NAMES[j]} {lead[i, j]:.4f}"
                                             for i in range(5) for j in range(5) if lead[i, j] > 0))
        print("  Schulze paths " + "  ".join(f"{NAMES[i]}>{NAMES[j]} {p[i, j]:.4f}"
                                             for i in range(5) for j in range(5) if i != j and p[i, j] > 0))
        print("  beaten by (max_f p_fe - p_ef) " + "  ".join(
            f"{NAMES[e]} {(p[:, e] - p[e, :]).max():.4f}" for e in range(5)))
        voters = Voters(first[None], d[None], rankings, probs[None])
        for name, method in (("FPTP", "fptp"), ("Borda", "borda"), ("Baldwin", "baldwin"),
                             ("Nanson", "nanson"), ("Condorcet", "condorcet"),
                             ("Schulze", "schulze"), ("Minimax", "minimax"), ("Black", "black"),
                             ("IRV", "irv")):
            winner, margin = MARGINS[method].evaluate(voters)
            print(f"  {name:9s} winner {'cycle' if winner[0] == CYCLE else NAMES[winner[0]]}, "
                  f"margin {margin[0]:.4f}")


def margin_fields():
    """The margin of FPTP and IRV over the square, with the borders of the regions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")
    norm = LogNorm(1e-4, 0.3, clip=True)
    for ax, (label, method) in zip(axes, (("FPTP", "fptp"), ("IRV", "irv"))):
        coords, _, margin = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)
        image = ax.pcolormesh(coords, coords, margin.T, norm=norm, cmap="gray", shading="nearest",
                              rasterized=True)
        for region in regions(method, CANDIDATES, UI_MODEL, FINAL_GRID):
            for polygon in region["polygons"]:
                for ring in polygon:
                    ax.plot(*np.reshape(ring, (-1, 2)).T, color="#edc948", lw=0.9)
        ax.scatter(*CANDIDATES.T, c=PALETTE[:5], s=45, edgecolors="k", zorder=3)
        for name, (x, y) in zip(NAMES, CANDIDATES):
            ax.annotate(name, (x + 0.015, y + 0.015), weight="bold", fontsize=9, color="#edc948")
        for (name, (x, y)), offset in zip(MARGIN_POINTS.items(), ((0.02, -0.065), (-0.085, 0.02))):
            ax.scatter(x, y, marker="+", color="#e15759", s=90, lw=1.5, zorder=4)
            ax.annotate(f"${name}$", (x + offset[0], y + offset[1]), color="#e15759", fontsize=11,
                        weight="bold", zorder=4)
        ax.plot([], [], color="#edc948", lw=0.9, label="border between winners")
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{label}: margin $\\mu$, Beta ({SPREAD}), D = {UI_DEVIATION}", fontsize=10)
    fig.colorbar(image, ax=axes, shrink=0.85, label="$\\mu$ (log scale)")
    _save_figure(fig, "margins")
    plt.close(fig)


def _draw_regions(ax, shapes):
    """Fill every polygon even-odd, as the UI does; outer rings solid, holes dashed on top."""
    for region in shapes:
        for polygon in region["polygons"]:
            rings = [np.reshape(ring, (-1, 2)) for ring in polygon]
            path = MplPath.make_compound_path(*[MplPath(ring, closed=True) for ring in rings])
            ax.add_patch(PathPatch(path, facecolor=PALETTE[region["winner"]], alpha=0.6, lw=0))
    for k in (0, 1):
        for region in shapes:
            for polygon in region["polygons"]:
                for ring in polygon[:1] if k == 0 else polygon[1:]:
                    ax.plot(*np.reshape(ring, (-1, 2)).T, color="k" if k == 0 else "#e15759",
                            lw=0.8 if k == 0 else 1.2, ls="-" if k == 0 else "--")


def polygon_example():
    """IRV regions as the web UI receives them while dragging: rings, orientation, holes."""
    coords, winner, margin = winners("irv", CANDIDATES, UI_MODEL, DRAG_GRID)
    shapes = regions("irv", CANDIDATES, UI_MODEL, DRAG_GRID)
    print(f"IRV polygons, Beta {SPREAD}, D = {UI_DEVIATION}, grid {DRAG_GRID}")
    total = 0.0
    for region in shapes:
        for polygon in region["polygons"]:
            areas = [_signed_area(ring) for ring in polygon]
            closed = all(ring[:2] == ring[-2:] for ring in polygon)
            total += sum(areas)
            print(f"  {NAMES[region['winner']]}: polygon of {len(polygon)} ring(s), vertices "
                  f"{[len(ring) // 2 - 1 for ring in polygon]}, signed areas "
                  + ", ".join(f"{a:+.6f}" for a in areas) + ("" if closed else " (not closed)"))
    print(f"  sum of all signed areas {total:.5f}; at grid {FINAL_GRID} " + "{:.5f}".format(sum(
        _signed_area(ring) for region in regions("irv", CANDIDATES, UI_MODEL, FINAL_GRID)
        for polygon in region["polygons"] for ring in polygon)))
    # B's holes are rings of C, reversed
    holes = [np.reshape(ring, (-1, 2)) for region in shapes if region["winner"] == B
             for polygon in region["polygons"] for ring in polygon[1:]]
    outers = [np.reshape(polygon[0], (-1, 2)) for region in shapes if region["winner"] == C
              for polygon in region["polygons"]]
    for hole in holes:
        match = [k for k, outer in enumerate(outers) if set(map(tuple, outer)) == set(map(tuple, hole))]
        print(f"  hole of B with {len(hole) - 1} vertices, lowest point {hole[hole[:, 1].argmin()]}, "
              f"= outer ring of C's polygon {match}")
    # one crossing on the border of B's larger hole: a grid edge along x from B to C
    (left, bottom), (right, top) = holes[0].min(axis=0), holes[0].max(axis=0)
    for j in np.flatnonzero((coords > bottom) & (coords < top)):
        i = np.flatnonzero((winner[:-1, j] == B) & (winner[1:, j] == C)
                           & (coords[:-1] > left - 0.01) & (coords[1:] < right + 0.01))
        if len(i):
            i = i[0]
            alpha, beta = margin[i, j], margin[i + 1, j]
            t = alpha / (alpha + beta)
            x = coords[i] + t * (coords[i + 1] - coords[i])
            print(f"  crossing at y = {coords[j]:.6f}: B wins at x = {coords[i]:.6f} with margin "
                  f"{alpha:.5f}, C at x = {coords[i + 1]:.6f} with margin {beta:.5f}; t = {t:.4f}, "
                  f"x = {x:.6f}, a vertex of the hole: {np.abs(holes[0] - (x, coords[j])).max(1).min() < 1e-6}")
            break

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    (x0, x1), (y0, y1) = HOLE_WINDOW
    for ax in axes:
        _draw_regions(ax, shapes)
        ax.scatter(*CANDIDATES.T, c=PALETTE[:5], s=45, edgecolors="k", zorder=3)
        for name, (x, y) in zip(NAMES, CANDIDATES):
            ax.annotate(name, (x + 0.006, y + 0.006), weight="bold", fontsize=9)
        ax.set_aspect("equal")
    axes[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=1))
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_title(f"IRV, Beta ({SPREAD}), D = {UI_DEVIATION}: polygons on a "
                      f"{DRAG_GRID} grid", fontsize=10)
    ax = axes[1]
    inside = (coords >= x0) & (coords <= x1), (coords >= y0) & (coords <= y1)
    gx, gy = np.meshgrid(coords[inside[0]], coords[inside[1]], indexing="ij")
    ax.scatter(gx, gy, c=[PALETTE[w] for w in winner[np.ix_(*inside)].ravel()], s=5, zorder=2)
    for hole in holes:  # arrows along B's holes: clockwise
        step = max(len(hole) // 8, 1)
        for k in range(0, len(hole) - 1, step):
            ax.annotate("", hole[k + 1], hole[k], zorder=4,
                        arrowprops={"arrowstyle": "-|>", "color": "#e15759", "lw": 1.2})
    ax.plot([], [], color="k", lw=0.8, label="outer ring (counter-clockwise)")
    ax.plot([], [], color="#e15759", lw=1.2, ls="--", label="hole of B (clockwise)")
    ax.legend(fontsize=8, loc="upper left", facecolor="white", framealpha=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_title("detail: grid points coloured by winner", fontsize=10)
    fig.tight_layout()
    _save_figure(fig, "polygons")
    plt.close(fig)

# ---------------------------------------------------------------- pixels at the geometric median

OUTERMOST = MEDIANS[0]  # the median closest to a wall


def _border_distances(model):
    """How far the pairwise majority borders are from the bisectors, at every point where
    a border crosses a line of the pixel grid: (with pixels at the medians along the axes,
    with pixels at the geometric medians). A crossing is placed along the grid edge by
    linear interpolation, and along the moved edge for the geometric medians, as
    margin/regions.py does."""
    above = ranking_cells.interpolate_to(pairwise_shares(CANDIDATES, model), model.medians, MEDIANS,
                                         model.transform, model.split)
    drawn = [np.stack(np.meshgrid(MEDIANS, MEDIANS, indexing="ij"), axis=-1),
             geometric_medians(model, MEDIANS)]
    distances = [[], []]
    for c, e in combinations(range(len(CANDIDATES)), 2):
        lead = above[..., c, e].astype(np.float64) - 0.5
        direction = CANDIDATES[e] - CANDIDATES[c]
        offset = (CANDIDATES[e] @ CANDIDATES[e] - CANDIDATES[c] @ CANDIDATES[c]) / 2
        for axis in (0, 1):
            before, after = np.moveaxis(lead, axis, 0)[:-1], np.moveaxis(lead, axis, 0)[1:]
            crossing = np.sign(before) != np.sign(after)
            t = before[crossing] / (before[crossing] - after[crossing])
            for points, out in zip(drawn, distances):
                points = np.moveaxis(points, axis, 0)
                p = points[:-1][crossing] + t[:, None] * (points[1:] - points[:-1])[crossing]
                out.append(np.abs(p @ direction - offset) / np.linalg.norm(direction))
    return [np.concatenate(d) for d in distances]


def _fill_regions(ax, shapes):
    """Every polygon filled even-odd in the colour of its winner; black: no Condorcet winner."""
    for region in shapes:
        for polygon in region["polygons"]:
            rings = [np.reshape(ring, (-1, 2)) for ring in polygon]
            path = MplPath.make_compound_path(*[MplPath(ring, closed=True) for ring in rings])
            ax.add_patch(PathPatch(path, facecolor=PALETTE[region["winner"]], lw=0))


def geometric_median():
    """Pixels at the geometric median of their voters: where g moves a pixel, the strip it
    leaves along the walls, and the Condorcet borders against the bisectors."""
    print("geometric median g of the voters with medians (m, 1/2) and (m, m): its first coordinate")
    for deviation in (0.2, DEVIATION):
        model = Model("beta", deviation, SPREAD)
        for m in (0.5, 0.7, 0.9, 0.98, 1 - OUTERMOST):
            (a, b), = ranking_cells.beta_params_at([m], deviation, SPREAD)
            g = geometric_median_at(model, [[m, 0.5], [m, m]])[:, 0]
            print(f"  D = {deviation} median {m:.4f}: g {g[0]:.3f} (m, 1/2), {g[1]:.3f} (m, m); "
                  f"mean {a / (a + b):.3f}")

    print("strip along the walls: distance of g from the wall for the outermost medians, "
          "in the middle of a wall and at a corner; part of the square that is no geometric median")
    for spread in RULES:
        for deviation in (0.1, 0.2, DEVIATION, 0.4):
            model = Model("beta", deviation, spread)
            g = geometric_medians(model, MEDIANS)
            outline = np.concatenate([g[:, 0], g[-1, 1:], g[-2::-1, -1], g[0, -2:0:-1]])
            closer = geometric_median_at(model, [[1e-6, 0.5], [1e-6, 1e-6]])[:, 0]
            print(f"  {spread:8s} D = {deviation}: middle {g[0, PIXELS // 2, 0]:.3f}, corner {g[0, 0, 0]:.3f}, "
                  f"empty {1 - _signed_area(outline):.1%}; with a median of 1e-6: "
                  f"middle {closer[0]:.3f}, corner {closer[1]:.4f}")

    print("distance of the pairwise majority borders from the bisectors, mean (largest): "
          "pixels at the medians along the axes -> at the geometric medians")
    for spread in RULES:
        for deviation in (0.2, DEVIATION):
            at_median, at_geometric = _border_distances(Model("beta", deviation, spread))
            print(f"  {spread:8s} D = {deviation}: {at_median.mean():.4f} ({at_median.max():.3f}) -> "
                  f"{at_geometric.mean():.4f} ({at_geometric.max():.3f}), "
                  f"{at_geometric.mean() / at_median.mean():.0%} of it, at {len(at_median)} crossings")

    model = Model("beta", DEVIATION, SPREAD)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (pixel_median, title) in zip(axes, (("marginal", "at the medians along the axes"),
                                                ("geometric", "at the geometric medians"))):
        _fill_regions(ax, regions("condorcet", CANDIDATES, model, FINAL_GRID, pixel_median))
        voronoi_lines(ax, CANDIDATES, colors="white", linewidths=0.9)
        ax.scatter(*CANDIDATES.T, c=PALETTE[:5], s=45, edgecolors="k", linewidths=1, zorder=3)
        for name, (x, y) in zip(NAMES, CANDIDATES):
            ax.annotate(name, (x + 0.015, y + 0.015), weight="bold", fontsize=9)
        ax.set_title(f"Condorcet winner, pixels {title}", fontsize=10)
    ax = axes[2]
    lines = np.concatenate([[OUTERMOST], np.arange(1, 10) / 10, [1 - OUTERMOST]])
    along = np.linspace(OUTERMOST, 1 - OUTERMOST, 400)
    for k, m in enumerate(lines):
        style = {"color": "k", "lw": 1.2} if k in (0, len(lines) - 1) else {"color": "0.55", "lw": 0.7}
        fixed = np.full_like(along, m)
        ax.plot(*geometric_median_at(model, np.column_stack([fixed, along])).T, **style)
        ax.plot(*geometric_median_at(model, np.column_stack([along, fixed])).T, **style)
    ax.set_title("lines of equal $m_x$ and of equal $m_y$, moved by $g$", fontsize=10)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
    fig.tight_layout()
    _save_figure(fig, "geometric")
    plt.close(fig)


# the candidates of the figure of electorates on a Condorcet border: orange and light blue
# share the border, dark blue is a third candidate far from it
BORDER_CANDIDATES = np.array([[0.11, 0.09], [0.86, 0.58], [0.31, 0.26]])
BORDER_COLORS = ["#1f77b4", "#7fa7d6", "#ff7f0e"]


def _fence_voter(model, medians, normal_, threshold, steps=200_000):
    """The average voter on the line normal_ . v = threshold, of the voters with the medians."""
    (ax_, bx_), (ay_, by_) = ranking_cells.beta_params_at(medians, model.deviation, model.spread)
    y = (np.arange(steps) + 0.5) / steps
    x = (threshold - normal_[1] * y) / normal_[0]
    inside = (x > 0) & (x < 1)
    weight = np.where(inside, beta_dist.pdf(np.clip(x, 1e-12, 1 - 1e-12), ax_, bx_), 0) * beta_dist.pdf(y, ay_, by_)
    height = np.sum(weight * y) / np.sum(weight)
    return np.array([(threshold - normal_[1] * height) / normal_[0], height])


def border_electorates(size=300, samples=3000, seed=1):
    """Three electorates on the Condorcet border between orange and light blue, drawn at
    their geometric medians (D = 0.3): where they are drawn, how far that is from the
    bisector, and the average voter on the fence between the two."""
    blue, light, orange = range(3)
    model = Model("beta", DEVIATION, SPREAD)
    m = grid(size, model.pixels)[1]
    d = voters_at(frozenset({PAIRWISE}), BORDER_CANDIDATES, model, size).pairwise.astype(np.float64)
    excess = d[..., orange, light] - 0.5  # > 0: a majority prefers orange
    nu = BORDER_CANDIDATES[light] - BORDER_CANDIDATES[orange]
    nu /= np.linalg.norm(nu)
    middle = BORDER_CANDIDATES[[light, orange]].mean(axis=0)
    threshold = middle @ nu

    def border(j):  # the x median where the majority flips, in the row of the y median m[j]
        row = excess[:, j]
        k = np.flatnonzero(np.sign(row[:-1]) != np.sign(row[1:]))[0]
        return m[k] + row[k] / (row[k] - row[k + 1]) * (m[k + 1] - m[k])

    rows = np.arange(1, len(m) - 1)
    pixels = np.array([[border(j), m[j]] for j in rows])
    drawn = geometric_median_at(model, pixels)
    side = (drawn - middle) @ nu  # across the bisector, + on light blue's side
    crossing = int(np.flatnonzero(np.sign(side[:-1]) != np.sign(side[1:]))[0])
    print(f"electorates on the orange|light-blue border, D = {DEVIATION}: the direction orange -> light blue is "
          f"{np.degrees(np.arctan2(nu[1], nu[0])):.0f} degrees above the x axis; the border meets the bisector "
          f"drawn at {np.round(drawn[crossing], 3)}")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    rng = np.random.default_rng(seed)
    for ax, (name, k) in zip(axes, (("top", len(rows) - 1), ("middle", crossing), ("bottom", 0))):
        (ax_, bx_), (ay_, by_) = ranking_cells.beta_params_at(pixels[k], model.deviation, model.spread)
        mean = np.array([ax_ / (ax_ + bx_), ay_ / (ay_ + by_)])
        fence = _fence_voter(model, pixels[k], nu, threshold)
        both = np.array([pixels[k][0], mean[1]])  # the median along x and the mean along y
        print(f"  {name}: medians {np.round(pixels[k], 3)}, drawn at {np.round(drawn[k], 3)}, mean {np.round(mean, 3)}, "
              f"average fence voter {np.round(fence, 3)}; across the bisector (% of the square, + light blue's side): "
              f"medians {100 * (pixels[k] - middle) @ nu:+.1f}, drawn {100 * side[k]:+.1f}, mean "
              f"{100 * (mean - middle) @ nu:+.1f}, (median x, mean y) {100 * (both - middle) @ nu:+.1f}")
        voters_ = np.column_stack([rng.beta(ax_, bx_, samples), rng.beta(ay_, by_, samples)])
        light_side = (voters_ - middle) @ nu > 0
        for chosen, color in ((~light_side, BORDER_COLORS[orange]), (light_side, BORDER_COLORS[light])):
            ax.scatter(*voters_[chosen].T, s=3, color=color, alpha=0.6, zorder=1)
        xs = np.array([0.0, 1.0])
        ax.plot(xs, (threshold - nu[0] * xs) / nu[1], "--", color="teal", lw=1.5,
                label="bisector, the 50/50 line of these voters")
        ax.scatter(*BORDER_CANDIDATES.T, s=120, color=BORDER_COLORS, edgecolors="black", zorder=4)
        ax.scatter(*drawn[k], s=110, color="black", zorder=5, label="drawn at: geometric median")
        ax.scatter(*fence, s=220, marker="*", color="red", edgecolors="black", zorder=5,
                   label="average voter on the fence")
        ax.axhline(drawn[k, 1], color="black", lw=0.8, ls=":")
        ax.axhline(fence[1], color="red", lw=0.8, ls=":")
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(f"{name}: drawn {100 * abs(side[k]):.1f}% of the square off the bisector\n"
                     f"height drawn {drawn[k, 1]:.2f}, of the average fence voter {fence[1]:.2f}", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save_figure(fig, "border_electorates", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------- score voting

# the ends and the default of the power slider of the web UI
POWERS = (1.0, 1.5, 2.0)


def _score(levels, power):
    return Highest(Tally(Score(levels, power=power)))


def _voronoi_at_medians(candidates, size):
    """The nearest candidate at each point of the grid returned by winners()."""
    medians = grid(size, PIXELS)[1]
    return nearest(candidates, np.stack(np.meshgrid(medians, medians, indexing="ij"), axis=-1))[0]


def approval():
    """Two levels: the voters who approve D (top row) and the diagrams (bottom row) of
    Score at each power of the slider, against the Voronoi diagram."""
    fig, axes = plt.subplots(2, len(POWERS), figsize=(10, 7), layout="constrained")
    lines = np.linspace(0, 1, 401)
    shade = LinearSegmentedColormap.from_list("approves", ["white", PALETTE[D]])
    ideal = _voronoi_at_medians(CANDIDATES, FINAL_GRID)[1:-1, 1:-1]
    print("Voronoi: share of the square " + "  ".join(
        f"{name} {(ideal == c).mean():.3f}" for c, name in enumerate(NAMES)))
    for k, power in enumerate(POWERS):
        cover = 1 - unscored(lines, lines, CANDIDATES, 2, 4, RANGE, power=power)  # the part approving
        print(f"Score(2, power={power:g}), cut at {0.5 ** (1 / power):.2f} of the way: approved by the voters "
              "of the square " + "  ".join(f"{name} {cover[c].mean():.3f}" for c, name in enumerate(NAMES))
              + f"; approved candidates per voter {cover.sum(axis=0).mean():.3f}")
        ax = axes[0, k]
        ax.imshow(cover[D].T, cmap=shade, vmin=0, vmax=1, origin="lower", extent=(0, 1, 0, 1), alpha=0.6)
        ax.scatter(*CANDIDATES.T, c=PALETTE[:5], s=45, edgecolors="k", linewidths=1, zorder=3)
        for name, (x, y) in zip(NAMES, CANDIDATES):
            ax.annotate(name, (x + 0.015, y + 0.015), weight="bold", fontsize=9)
        ax.set_title(f"voters who approve D, p = {power:g}", fontsize=10)
        winner = winners(_score(2, power), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        print(f"  share of the square won " + "  ".join(
            f"{name} {(winner == c).mean():.3f}" for c, name in enumerate(NAMES))
            + f"; not won by the nearest candidate {(winner != ideal).mean():.3f}")
        show(axes[1, k], _score(2, power), UI_MODEL,
             f"Score, 2 levels, p = {power:g}")
    for name in ("fptp", "borda", "schulze"):
        winner = winners(name, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        print(f"{name}: share of the square won " + "  ".join(
            f"{n} {(winner == c).mean():.3f}" for c, n in enumerate(NAMES)))
    _save_figure(fig, "approval")
    plt.close(fig)


def score_voting():
    """Six levels, the default: Score at each power of the slider next to the Voronoi
    diagram, with the mean score of each candidate."""
    fig, axes = plt.subplots(1, 1 + len(POWERS), figsize=(13, 3.6), layout="constrained")
    ideal = _voronoi_at_medians(CANDIDATES, FINAL_GRID)[1:-1, 1:-1]
    show(axes[0], "voronoi", None, "Voronoi (no voters)")
    lines = np.linspace(0, 1, 401)
    for ax, power in zip(axes[1:], POWERS):
        winner = winners(_score(6, power), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        short = unscored(lines, lines, CANDIDATES, 6, 4, RANGE, power=power)
        print(f"Score(6, power={power:g}): share of the square won " + "  ".join(
            f"{name} {(winner == c).mean():.3f}" for c, name in enumerate(NAMES))
            + f"; not won by the nearest {(winner != ideal).mean():.3f}; mean score of the voters of the "
            "square " + "  ".join(f"{name} {5 - short[c].mean():.2f}" for c, name in enumerate(NAMES)))
        show(ax, _score(6, power), UI_MODEL, f"Score, 6 levels, p = {power:g}")
    _save_figure(fig, "score")
    plt.close(fig)


# the score ballots compared with the Voronoi diagram on random candidates: Score at the
# powers of the slider, and the other rules of yeelab.score
AGAINST_VORONOI = {**{f"Score, p = {p:g}": (lambda levels, p=p: Score(levels, power=p)) for p in POWERS},
                   "ScoreAvg": ScoreAvg, "ScoreDH": ScoreDH, "ScoreHybrid": ScoreHybrid,
                   "ScoreCluster": ScoreCluster}


def score_against_voronoi(layouts=60, size=64):
    """Over random layouts of 3 to 7 candidates, every other one with two of them 0.08 to
    0.2 apart, voters of the web UI's default: the part of the square not won by the
    nearest candidate (Voronoi, at the median of the voters), and the candidates who win
    less than a quarter of their Voronoi cell, per diagram."""
    rng = np.random.default_rng(1)
    sets = []
    for k in range(layouts):
        candidates = rng.uniform(0.1, 0.9, (rng.integers(3, 8), 2))
        if k % 2:
            angle, apart = rng.uniform(0, 2 * np.pi), rng.uniform(0.08, 0.2)
            candidates[1] = np.clip(candidates[0] + apart * np.array([np.cos(angle), np.sin(angle)]), 0.05, 0.95)
        sets.append(candidates)
    print(f"against the Voronoi diagram, {layouts} random layouts, D = {UI_DEVIATION}: part of the square not "
          "won by the nearest candidate, and candidates who lose three quarters of their cell")
    for levels in (2, 6):
        for name, ballot in AGAINST_VORONOI.items():
            wrong, lost = [], []
            for candidates in sets:
                ideal = _voronoi_at_medians(candidates, size)
                winner = winners(Highest(Tally(ballot(levels))), candidates, UI_MODEL, size)[1]
                area = np.bincount(winner.ravel(), minlength=len(candidates))
                cell = np.bincount(ideal.ravel(), minlength=len(candidates))
                wrong.append((winner != ideal).mean())
                lost.append(np.sum((cell > 0.02 * cell.sum()) & (area < 0.25 * cell)))
            print(f"  {levels} levels, {name:12s} {np.mean(wrong):.1%}  {np.mean(lost):.2f}")


def metric_region():
    """The region the metrics average over (margin/metrics.py) for four layouts, over their
    Voronoi diagrams, D = 0.2: the hull of the candidates (grey), the Voronoi vertices
    inside the square and within FOCUS_REACH * D of it (diamonds) and those left out (crosses),
    and the border of the region, the hull of both rounded by D / 4."""
    layouts = [
        ("two candidates", [[0.614, 0.792], [0.245, 0.336]]),
        ("a candidate in the middle", [[0.562, 0.704], [0.297, 0.561], [0.567, 0.399], [0.472, 0.552]]),
        ("cluster and outlier", [[0.42, 0.45], [0.50, 0.52], [0.53, 0.42], [0.86, 0.82]]),
        ("nearly in line: a far vertex", [[0.2, 0.5], [0.5, 0.59], [0.8, 0.5]]),
    ]
    fig, axes = plt.subplots(1, len(layouts), figsize=(14, 3.9), layout="constrained")
    for ax, (title, points) in zip(axes, layouts):
        candidates = np.array(points)
        coords = (np.arange(400) + 0.5) / 400
        cells = nearest(candidates, np.stack(np.meshgrid(coords, coords, indexing="xy"), axis=-1))[0]
        ax.imshow(np.array([matplotlib.colors.to_rgb(color) for color in PALETTE])[cells], origin="lower",
                  extent=(0, 1, 0, 1), alpha=0.45)
        ax.scatter(*candidates.T, c=PALETTE[:len(candidates)], s=45, edgecolors="k", linewidths=1, zorder=5)
        for name, (x, y) in zip(NAMES, candidates):
            ax.annotate(name, (x + 0.015, y + 0.015), weight="bold", fontsize=9, zorder=5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
        hull = convex_hull(candidates)
        ax.plot(*np.vstack([hull, hull[:1]]).T, color="0.35", lw=1, ls="--", zorder=2)
        try:
            vertices = Voronoi(candidates).vertices
        except Exception:  # fewer than three candidates
            vertices = np.empty((0, 2))
        inside = ((vertices >= 0) & (vertices <= 1)).all(axis=1)
        kept = inside & (hull_distance(vertices, hull) <= FOCUS_REACH * UI_DEVIATION)
        ax.scatter(*vertices[kept].T, marker="D", s=40, c="w", edgecolors="k", linewidths=1.2, zorder=4)
        ax.scatter(*vertices[inside & ~kept].T, marker="x", s=40, c="k", linewidths=1.5, zorder=4)
        outline = focus_outline(candidates, UI_DEVIATION)
        ax.plot(*np.vstack([outline, outline[:1]]).T, color="k", lw=2, zorder=3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    _save_figure(fig, "metric_region")
    plt.close(fig)


# the shares of bullet voters in the figure, and those the text quotes for every method
def _judgment(levels, power):
    return Highest(Tally(Score(levels, power=power), statistic="median"))


def majority_judgment():
    """Majority judgment on the ballot of Score at the default power, with 3, 6 and 11
    levels, next to Score with 6: the share of the square each candidate wins, the part
    not won by the nearest candidate or by Score's winner, and the part where the two
    candidates ahead have the same majority grade, so that the tie-break decides."""
    power = POWERS[1]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    ideal = _voronoi_at_medians(CANDIDATES, FINAL_GRID)[1:-1, 1:-1]
    score = winners(_score(6, power), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
    show(axes[0], _score(6, power), UI_MODEL, f"Score, 6 levels, p = {power:g}")
    for ax, levels in zip(axes[1:], (3, 6, 11)):
        method = _judgment(levels, power)
        winner = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        shares = voters_at(method.needs, CANDIDATES, UI_MODEL, FINAL_GRID).graded[Graded(Scored(levels, power=power))]
        shares = shares[1:-1, 1:-1]
        ahead = np.argsort(-majority_totals(shares), axis=-1, kind="stable")[..., :2]
        grade = np.take_along_axis(majority_grades(shares), ahead, axis=-1)
        print(f"majority judgment, {levels} levels, p = {power:g}: share of the square won " + "  ".join(
            f"{name} {(winner == c).mean():.3f}" for c, name in enumerate(NAMES))
            + f"; not won by the nearest {(winner != ideal).mean():.3f}, by Score's winner (6 levels) "
            f"{(winner != score).mean():.3f}; the two ahead with one majority grade "
            f"{(grade[..., 0] == grade[..., 1]).mean():.3f}")
        show(ax, method, UI_MODEL, f"Majority judgment, {levels} levels")
    _save_figure(fig, "majority_judgment")
    plt.close(fig)


BULLET_SHARES = (0, 0.5, 1)
BULLET_QUOTED = (0.25, 0.5)


def bullet():
    """Borda, Schulze and Score where none, half and all of the voters bullet vote (the
    voters of the UI), and for every method the part of the square where bullet voters
    give the pixel another winner."""
    rows = [("Borda", BUILD_METHODS["borda"]), ("Schulze", BUILD_METHODS["schulze"]),
            ("Score", BUILD_METHODS["score"])]
    fig, axes = plt.subplots(len(rows), len(BULLET_SHARES), figsize=(10, 10.2), layout="constrained")
    for row, (label, method) in enumerate(rows):
        for col, share in enumerate(BULLET_SHARES):
            show(axes[row, col], Bullet(method, share), UI_MODEL, f"{label}, {share:.0%} bullet voters")
    _save_figure(fig, "bullet")
    plt.close(fig)
    fptp = winners("fptp", CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
    for name, method in BUILD_METHODS.items():
        if name in UNSUPPORTED["bullet"]:  # bullet voters do not apply to it
            continue
        sincere = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        changed = [(winners(Bullet(method, share), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1] != sincere).mean()
                   for share in BULLET_QUOTED]
        everyone = winners(Bullet(method, 1), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        print(f"bullet voting, {name}: another winner at " + "  ".join(
            f"{share:.0%} {part:.3f}" for share, part in zip(BULLET_QUOTED, changed))
            + f"; sincere not FPTP {(sincere != fptp).mean():.3f}; all bullet not FPTP {(everyone != fptp).mean():.3f}")


def burial():
    """Borda, the Condorcet winner and Score where none, half and all of the voters bury
    (the voters of the UI), and for every method the part of the square where burying
    voters give the pixel another winner, one who is neither frontrunner (a dark horse)
    or, for the Condorcet winner, none."""
    rows = [("Borda", BUILD_METHODS["borda"]), ("Condorcet winner", BUILD_METHODS["condorcet"]),
            ("Score", BUILD_METHODS["score"])]
    fig, axes = plt.subplots(len(rows), len(BULLET_SHARES), figsize=(10, 10.2), layout="constrained")
    for row, (label, method) in enumerate(rows):
        for col, share in enumerate(BULLET_SHARES):
            show(axes[row, col], Burial(method, share), UI_MODEL, f"{label}, {share:.0%} burying")
    _save_figure(fig, "burial")
    plt.close(fig)
    medians = grid(FINAL_GRID, PIXELS)[1]
    first = ranking_cells.interpolate_to(
        first_choice_shares_at(CANDIDATES, UI_MODEL), UI_MODEL.medians, medians, UI_MODEL.transform,
        UI_MODEL.split)[1:-1, 1:-1]
    frontrunners = np.argsort(-first, axis=-1, kind="stable")[..., :2]
    for name, method in BUILD_METHODS.items():
        if name == "star" or name in UNSUPPORTED["burial"]:
            continue
        sincere = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        parts = []
        for share in (0.25, 0.5, 1):
            winner = winners(Burial(method, share), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
            dark = (winner[..., None] != frontrunners).all(axis=-1) & (winner != CYCLE)
            parts.append(f"{share:.0%}: another winner {(winner != sincere).mean():.3f}, dark horse {dark.mean():.3f}, "
                         f"no winner {(winner == CYCLE).mean():.3f}")
        sincere_dark = ((sincere[..., None] != frontrunners).all(axis=-1) & (sincere != CYCLE)).mean()
        print(f"burial, {name}: sincere dark horse {sincere_dark:.3f}; " + "; ".join(parts))


BURIAL_RULES = [("Both camps", {}), ("Only if it pays", {"only_if_pays": True}),
                ("Answered", {"only_if_pays": True, "answered": True})]


def burial_rules():
    """Borda, Nanson and Score where half of the voters bury (the voters of the UI): both
    camps everywhere, only where it pays, and only where it pays and the winner's camp has
    no answer. For every method and either poll, the first choices and the method's own
    count, the part of the square where the sincere winner is neither frontrunner, where
    each rule gives the pixel another winner, and a dark horse."""
    rows = [("Borda", BUILD_METHODS["borda"]), ("Nanson", BUILD_METHODS["nanson"]), ("Score", BUILD_METHODS["score"])]
    fig, axes = plt.subplots(len(rows), len(BURIAL_RULES), figsize=(10, 10.2), layout="constrained")
    for row, (label, method) in enumerate(rows):
        for col, (rule, options) in enumerate(BURIAL_RULES):
            show(axes[row, col], Burial(method, 0.5, **options), UI_MODEL, f"{label}, {rule[0].lower() + rule[1:]}")
    _save_figure(fig, "burial_rules")
    plt.close(fig)
    for name, method in BUILD_METHODS.items():
        if name in UNSUPPORTED["burial"]:
            continue
        sincere = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        for poll_name, poll in (("first choices", POLL), ("own count", own_poll(method))):
            frontrunners = poll.select(voters_at(poll.needs, CANDIDATES, UI_MODEL, FINAL_GRID))[0][1:-1, 1:-1]

            def dark(winner):
                """Where the winner is neither frontrunner."""
                named = np.take_along_axis(frontrunners, np.maximum(winner, 0)[..., None], axis=-1)[..., 0]
                return ((winner != CYCLE) & ~named).mean()

            parts = []
            for rule, options in BURIAL_RULES:
                winner = winners(Burial(method, 0.5, poll=poll, **options), CANDIDATES, UI_MODEL, FINAL_GRID)[1]
                winner = winner[1:-1, 1:-1]
                parts.append(f"{rule}: another winner {(winner != sincere).mean():.4f}, dark horse {dark(winner):.4f}")
            print(f"burial rules, {name}, poll by {poll_name}: sincere dark horse {dark(sincere):.4f}; "
                  + "; ".join(parts), flush=True)


def compromise():
    """FPTP, Borda and Score where none, half and all of the voters compromise (the voters
    of the UI), and for every method the part of the square where compromising voters
    give the pixel another winner, and the part D wins."""
    rows = [("FPTP", BUILD_METHODS["fptp"]), ("Borda", BUILD_METHODS["borda"]), ("Score", BUILD_METHODS["score"])]
    fig, axes = plt.subplots(len(rows), len(BULLET_SHARES), figsize=(10, 10.2), layout="constrained")
    for row, (label, method) in enumerate(rows):
        for col, share in enumerate(BULLET_SHARES):
            show(axes[row, col], Compromise(method, share), UI_MODEL, f"{label}, {share:.0%} compromising")
    _save_figure(fig, "compromise")
    plt.close(fig)
    for name, method in BUILD_METHODS.items():
        if name == "star" or name in UNSUPPORTED["compromise"]:
            continue
        sincere = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        parts = []
        for share in (0.25, 0.5, 1):
            winner = winners(Compromise(method, share), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
            parts.append(f"{share:.0%}: another winner {(winner != sincere).mean():.3f}, D {(winner == D).mean():.3f}")
        print(f"compromise, {name}: D sincere {(sincere == D).mean():.3f}; " + "; ".join(parts))


TILT = 3.0  # of the tilted figures: the odds of the left and the right wall differ e^3 = 20 times
TILT_SHARE = 0.5


def tilt():
    """Borda, the Condorcet winner and Score where half of the voters at the centre bury,
    as many everywhere, more of them to the left and more to the right (the voters of the
    UI), and for every method the part of the square where they give the pixel another
    winner than sincere voters, and where its winner is a dark horse or there is none."""
    rows = [("Borda", BUILD_METHODS["borda"]), ("Condorcet winner", BUILD_METHODS["condorcet"]),
            ("Score", BUILD_METHODS["score"])]
    tilts = [("as many everywhere", (0.0, 0.0)), ("more to the left", (-TILT, 0.0)),
             ("more to the right", (TILT, 0.0))]
    fig, axes = plt.subplots(len(rows), len(tilts), figsize=(10, 10.2), layout="constrained")
    for row, (label, method) in enumerate(rows):
        for col, (where, direction) in enumerate(tilts):
            show(axes[row, col], Burial(method, TILT_SHARE, tilt=direction), UI_MODEL, f"{label}, burying {where}")
    _save_figure(fig, "tilt")
    plt.close(fig)
    medians = grid(FINAL_GRID, PIXELS)[1]
    first = ranking_cells.interpolate_to(
        first_choice_shares_at(CANDIDATES, UI_MODEL), UI_MODEL.medians, medians, UI_MODEL.transform,
        UI_MODEL.split)[1:-1, 1:-1]
    frontrunners = np.argsort(-first, axis=-1, kind="stable")[..., :2]
    for name, method in BUILD_METHODS.items():
        if name in UNSUPPORTED["burial"]:
            continue
        sincere = winners(method, CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
        parts = []
        for where, direction in tilts:
            winner = winners(Burial(method, TILT_SHARE, tilt=direction), CANDIDATES, UI_MODEL, FINAL_GRID)[1][1:-1, 1:-1]
            dark = (winner[..., None] != frontrunners).all(axis=-1) & (winner != CYCLE)
            parts.append(f"{where}: another winner {(winner != sincere).mean():.3f}, dark horse {dark.mean():.3f}, "
                         f"no winner {(winner == CYCLE).mean():.3f}")
        print(f"tilted burial, {name}: " + "; ".join(parts))


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    spread_shapes()
    spread_densities()
    cycle_counts()
    spread_rules()
    large_powers()
    irv_round()
    profiles = {name: profile(name) for name in ("beta", "normal")}
    beta_shapes()
    compare(profiles)
    pull_example()
    voronoi_slivers()
    fptp_edge(profiles)
    blur_corner()
    seven_fptp()
    voters_wall()
    collinear()
    disconnected_fptp()
    schulze_notch()
    stochastic_order()
    margin_example()
    margin_fields()
    polygon_example()
    geometric_median()
    border_electorates()
    approval()
    score_voting()
    score_against_voronoi()
    metric_region()
    majority_judgment()
    bullet()
    burial()
    burial_rules()
    compromise()
    tilt()
