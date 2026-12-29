"""Degree distribution, structural equivalence, and the test on movement between regions.

Degree distribution: slides "Measures and Metrics, Networks". Structural equivalence (cosine
similarity): slides "Measures and Metrics, Nodes". Both read ties as binary.
"""
import json
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIGURES, KINDS, PROCESSED, RAW, RESULTS, ROOT, SEASONS, SEED, attributes,
                    load_network, permutation_p)

MIN_TAIL = 20      # fewer nodes than this are not enough to fit an exponent
MIN_DEGREE = 8     # very small characters are often equivalent only because they share one scene


def power_law(degrees):
    """alpha = 1 + n / sum(ln(d / (dmin - 1/2))), with the dmin that gives the best fit (smallest KS)."""
    best = None
    for dmin in range(2, max(degrees)):
        tail = np.sort(degrees[degrees >= dmin])
        if len(tail) < MIN_TAIL:
            break
        alpha = 1 + len(tail) / np.log(tail / (dmin - 0.5)).sum()
        values = np.unique(tail)
        seen = np.array([(tail >= v).mean() for v in values])
        model = ((values - 0.5) / (dmin - 0.5)) ** (1 - alpha)
        ks = np.abs(seen - model).max()
        if best is None or ks < best["ks"]:
            best = dict(alpha=alpha, dmin=dmin, tail_nodes=len(tail), ks=ks)
    return best


TRIO = [("Tyrion Lannister", "Sansa Stark"), ("Tyrion Lannister", "Jon Snow"), ("Sansa Stark", "Jon Snow")]
camp = attributes().camp.dropna()
network_rows, distribution, pairs, summary = [], [], [], []
measures = pd.read_csv(RESULTS / "network_measures.csv").set_index(["kind", "season"])
for kind in KINDS:
    for season in SEASONS:
        graph = load_network(kind, season)
        degrees = np.array([d for _, d in graph.degree()])
        known = measures.loc[(kind, season)]
        network_rows.append(dict(kind=kind, season=season, density=known.density,
                                 connectedness=known.connectedness, centralisation=known.centralisation,
                                 mean_degree=degrees.mean(), median_degree=np.median(degrees),
                                 max_degree=degrees.max(),
                                 top_tenth_share=np.sort(degrees)[::-1][:len(degrees) // 10].sum() / degrees.sum(), **power_law(degrees)))
        for d in range(1, degrees.max() + 1):
            distribution.append((kind, season, d, (degrees == d).mean(), (degrees >= d).mean()))
        big = sorted(n for n, d in graph.degree() if d >= MIN_DEGREE)
        for a, b in combinations(big, 2):
            shared = len(set(graph[a]) & set(graph[b]))
            cosine = shared / np.sqrt(graph.degree(a) * graph.degree(b))
            union = len(set(graph[a]) | set(graph[b]))
            pairs.append((kind, season, a, b, shared, cosine, shared / union, graph.has_edge(a, b)))
        here = pd.DataFrame([x for x in pairs if x[:2] == (kind, season)],
                            columns=["k", "s", "a", "b", "n", "cosine", "jaccard", "tied"])
        coded = here[here.a.isin(camp.index) & here.b.isin(camp.index)]
        same = coded.a.map(camp) == coded.b.map(camp)
        row = dict(kind=kind, season=season, characters=len(big), mean_cosine=here.cosine.mean(),
                   nothing_in_common=here.n.eq(0).mean(),
                   same_camp=coded.cosine[same].mean(), different_camp=coded.cosine[~same].mean())
        for a, b in TRIO:
            shared = len(set(graph[a]) & set(graph[b]))
            row[f"{a.split()[0]}-{b.split()[0]}"] = shared / np.sqrt(graph.degree(a) * graph.degree(b))
        summary.append(row)

table = pd.DataFrame(network_rows)
table.round(4).to_csv(RESULTS / "slide_measures.csv", index=False)
pd.DataFrame(distribution, columns=["kind", "season", "degree", "share", "share_or_more"]
             ).round(4).to_csv(RESULTS / "degree_distribution.csv", index=False)
similar = pd.DataFrame(pairs, columns=["kind", "season", "a", "b", "common_neighbours", "cosine", "jaccard", "tied"])
similar = similar.sort_values(["kind", "season", "cosine", "a", "b"], ascending=[True, True, False, True, True])
similar.groupby(["kind", "season"]).head(20).round(4).to_csv(RESULTS / "structural_equivalence.csv", index=False)

summary = pd.DataFrame(summary)
summary.round(4).to_csv(RESULTS / "equivalence_summary.csv", index=False)

# ---------- Do characters who change region connect more? ----------
# Regions are the "location" field of the scene list. We compare characters of the same season with
# the same amount of scenes: ranks, with the rank of the number of scenes taken out.
raw = json.load(open(RAW / "lancaster" / "episodes.json"))["episodes"]
region = {f"S{e['seasonNum']}E{e['episodeNum']:02d}-{i:03d}": s["location"]
          for e in raw for i, s in enumerate(e["scenes"], 1)}
seen = pd.read_csv(PROCESSED / "scene_bipartite.csv")
seen["region"] = seen.scene.map(region)
moves = seen.groupby(["season", "character"]).agg(regions=("region", "nunique"), scenes=("scene", "nunique")).reset_index()
nodes = pd.read_csv(RESULTS / "node_measures.csv").query("kind == 'scene'").merge(moves, on=["season", "character"])
nodes = nodes[nodes.scenes >= 3]
moves.to_csv(RESULTS / "regions.csv", index=False)


def residual(values, control):
    y, z = values.rank(), control.rank()
    y, z = (y - y.mean()) / len(y), (z - z.mean()) / len(z)
    return y - z * (y @ z) / (z @ z)


rng = np.random.default_rng(SEED)
tests = []
for measure in ("strength", "betweenness", "betweenness_binary"):
    parts = [(residual(g.regions, g.scenes).to_numpy(), residual(g[measure], g.scenes).to_numpy())
             for _, g in nodes.groupby("season")]
    scale = np.sqrt(sum(x @ x for x, _ in parts) * sum(y @ y for _, y in parts))
    observed = sum(x @ y for x, y in parts) / scale
    null = [sum(rng.permutation(x) @ y for x, y in parts) / scale for _ in range(5000)]
    by_season = [x @ y / np.sqrt((x @ x) * (y @ y)) for x, y in parts]
    tests.append(dict(measure=measure, cases=len(nodes), partial_r=observed, p=permutation_p(observed, null, True),
                      **{f"s{s}": v for s, v in zip(SEASONS, by_season)}))
tests = pd.DataFrame(tests)
tests.round(4).to_csv(RESULTS / "movement_test.csv", index=False)

# ---------- Does the count of top-10 places depend on how we count? ----------
every = pd.read_csv(RESULTS / "node_measures.csv")
five = ["degree", "strength", "eigenvector", "closeness", "betweenness"]
counts = []
for label, used, size in (("five measures, top 10", five, 10), ("without degree, top 10", five[1:], 10),
                          ("five measures, top 5", five, 5)):
    top = pd.concat([group.nlargest(size, measure)[["character", "kind"]]
                     for _, group in every.groupby(["kind", "season"]) for measure in used])
    places = top.value_counts(["character", "kind"]).unstack(fill_value=0)
    places["total"] = places.sum(axis=1)
    counts.append(places.sort_values("total", ascending=False).head(6).assign(variant=label).reset_index())
counts = pd.concat(counts)
counts.to_csv(RESULTS / "top10_variants.csv", index=False)
print(counts.to_string(index=False))

# ---------- Figure ----------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Tinos"],
                     "font.size": 9, "axes.edgecolor": "#b5b4ab", "axes.labelcolor": "#555555",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe5",
                     "axes.axisbelow": True, "pdf.fonttype": 42})
fig, (left, right) = plt.subplots(1, 2, figsize=(6.0, 2.5), layout="constrained")
spread = pd.DataFrame(distribution, columns=["kind", "season", "degree", "share", "more"]).query("kind == 'scene' and more > 0")
for season, colour, marker in ((1, BLUE, "o"), (5, ORANGE, "s"), (8, AQUA, "^")):
    d = spread[(spread.season == season) & (spread.share > 0)]
    left.plot(d.degree, d.more, color=colour, marker=marker, ms=3.5, lw=1.4, label=f"Season {season}")
left.set(xscale="log", yscale="log", xlabel="Degree d", ylabel="Share with degree d or more")
left.set_title("Degree distribution", fontsize=9)
left.legend(frameon=False, fontsize=8, loc="lower left")
scene = summary[summary.kind == "scene"]
for (a, b), colour, marker in zip(TRIO, (BLUE, ORANGE, AQUA), ("o", "s", "^")):
    a, b = a.split()[0], b.split()[0]
    right.plot(scene.season, scene[f"{a}-{b}"], color=colour, marker=marker, ms=4, lw=1.4, label=f"{a} and {b}")
right.set(xlabel="Season", ylabel="Cosine similarity", ylim=(-0.03, 1.32), xticks=list(SEASONS), yticks=[0, .25, .5, .75, 1])
right.set_title("Contacts in common", fontsize=9)
right.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
fig.savefig(FIGURES / "roles.pdf")

# LaTeX table
lines = [r"\begin{tabular}{crrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Interaction} & \multicolumn{4}{c}{Scene} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         "Season" + r" & Density & Conn. & Centr. & $\alpha$" * 2 + r" \\", r"\midrule"]
for season in SEASONS:
    cells = []
    for kind in KINDS:
        r = table[(table.kind == kind) & (table.season == season)].iloc[0]
        cells += [f"{r.density:.2f}", f"{r.connectedness:.2f}", f"{r.centralisation:.2f}", f"{r.alpha:.2f}"]
    lines.append(f"{season} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "report" / "tables" / "slide_measures.tex").write_text("\n".join(lines) + "\n")
print(table.round(2).to_string(index=False))
print(summary.round(2).to_string(index=False))
print(tests.round(3).to_string(index=False))
