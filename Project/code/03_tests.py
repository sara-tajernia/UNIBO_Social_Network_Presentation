"""Hypothesis tests. All p-values come from permutations (monadic, dyadic/QAP, network level)."""
from itertools import combinations, permutations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from common import (KINDS, PROCESSED, RESULTS, SEASONS, SEED, attributes, load_network,
                    permutation_p)

MEASURES = ["degree", "strength", "eigenvector", "closeness", "betweenness"]
BINARY = ["closeness_binary", "betweenness_binary"]     # paths that ignore the weights
N_PERM = 5000
rng = np.random.default_rng(SEED)
nodes = pd.read_csv(RESULTS / "node_measures.csv")
network = pd.read_csv(RESULTS / "network_measures.csv")
attrs = attributes()


def spearman_test(x, y, n=N_PERM):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
    rho = float(rx @ ry / len(rx))
    null = np.array([rx @ rng.permutation(ry) for _ in range(n)]) / len(rx)
    return rho, permutation_p(rho, null, two_sided=True)


# 1. Do the measures agree inside one network?
rows = []
for (kind, season), t in nodes.groupby(["kind", "season"]):
    for a, b in combinations(MEASURES, 2):
        top_a, top_b = (set(t.nlargest(10, m).character) for m in (a, b))
        rows.append((kind, season, a, b, spearmanr(t[a], t[b])[0], len(top_a & top_b)))
pd.DataFrame(rows, columns=["kind", "season", "a", "b", "rho", "top10_shared"]).to_csv(
    RESULTS / "measure_agreement.csv", index=False)

# 2. Trend over the seasons (8 values, so all 40,320 orders can be checked)
orders = np.array(list(permutations(range(8))), dtype=float)
orders -= orders.mean(axis=1, keepdims=True)
rows = []
for kind in KINDS:
    t = network[network.kind == kind].sort_values("season")
    for m in ["density", "mean_degree", "compactness", "modularity", "modularity_z",
              "transitivity", "centralisation", "core_fit", "path_length"]:
        y = rankdata(t[m]) - 4.5
        null = orders @ y / 42
        rho = (np.arange(8) - 3.5) @ y / 42
        rows.append((kind, m, rho, float(np.mean(np.abs(null) >= abs(rho) - 1e-9))))
pd.DataFrame(rows, columns=["kind", "measure", "rho", "p"]).to_csv(RESULTS / "season_trends.csv", index=False)

# 2b. Are the two last seasons the two least modular ones? 1 of the 28 possible pairs
for kind in KINDS:
    t = network[network.kind == kind].set_index("season").modularity
    pairs = [t[list(p)].sum() for p in combinations(SEASONS, 2)]
    print(kind, "S7-S8 modularity, exact p =", np.mean(np.array(pairs) <= t[[7, 8]].sum() + 1e-12))

# 3. Homophily: assortativity by gender and camp against shuffled labels
rows = []
for kind in KINDS:
    for season in SEASONS:
        g = load_network(kind, season)
        for field in ("gender", "camp"):
            known = [n for n in g if n in attrs.index and isinstance(attrs.at[n, field], str)]
            a = nx.to_numpy_array(g, nodelist=known, weight=None)
            codes = pd.factorize(attrs.loc[known, field])[0]

            def assort(c):
                one_hot = np.eye(codes.max() + 1)[c]
                e = one_hot.T @ a @ one_hot
                e /= e.sum()
                expected = (e.sum(0) * e.sum(1)).sum()
                return (np.trace(e) - expected) / (1 - expected)

            r = assort(codes)
            null = [assort(rng.permutation(codes)) for _ in range(N_PERM)]
            same = codes[:, None] == codes[None, :]
            rows.append((kind, season, field, len(known), r, np.mean(null), permutation_p(r, null, True),
                         a[same].sum() / a.sum()))
pd.DataFrame(rows, columns=["kind", "season", "attribute", "nodes", "r", "null_mean", "p", "same_share"]
             ).to_csv(RESULTS / "homophily.csv", index=False)

# 4. Does the definition of a tie matter? Same season, characters present in both networks.
rows = []
for season in SEASONS:
    a_net, b_net = (load_network(k, season) for k in KINDS)
    common = sorted(set(a_net) & set(b_net))
    ta, tb = (nodes[(nodes.kind == k) & (nodes.season == season)].set_index("character") for k in KINDS)
    row = {"season": season, "only_interaction": len(a_net) - len(common),
           "only_scene": len(b_net) - len(common), "common": len(common)}
    for m in MEASURES + BINARY:
        row[f"rho_{m}"], row[f"p_{m}"] = spearman_test(ta.loc[common, m], tb.loc[common, m])
        row[f"top10_{m}"] = len(set(ta.nlargest(10, m).index) & set(tb.nlargest(10, m).index))
    A, B = (nx.to_numpy_array(g, nodelist=common) for g in (a_net, b_net))
    upper = np.triu_indices(len(common), 1)
    x, y = np.log1p(A)[upper], np.log1p(B)
    row["qap_r"] = np.corrcoef(x, y[upper])[0, 1]
    null = []
    for _ in range(2000):
        p = rng.permutation(len(common))
        null.append(np.corrcoef(x, y[np.ix_(p, p)][upper])[0, 1])
    row["qap_p"] = permutation_p(row["qap_r"], null)
    both, either = ((A > 0) & (B > 0))[upper].sum(), ((A > 0) | (B > 0))[upper].sum()
    row["jaccard"] = both / either
    row["ties_interaction_not_scene"] = ((A > 0) & (B == 0))[upper].sum() / (A > 0)[upper].sum()
    row["ties_scene_not_interaction"] = ((A == 0) & (B > 0))[upper].sum() / (B > 0)[upper].sum()
    rows.append(row)
pd.DataFrame(rows).to_csv(RESULTS / "tie_definition.csv", index=False)

# 4b. Dead characters that still rank high in the interaction network
deaths = pd.read_csv(PROCESSED / "deaths.csv")
ghosts = nodes[nodes.kind == "interaction"].copy()
for m in MEASURES + BINARY:
    ghosts[f"rank_{m}"] = ghosts.groupby("season")[m].rank(ascending=False, method="min")
ghosts = ghosts.merge(deaths[["character", "season"]].rename(columns={"season": "died"}), on="character")
ghosts = ghosts[ghosts.season > ghosts.died].sort_values(["season", "rank_betweenness"])
ghosts.to_csv(RESULTS / "dead_characters.csv", index=False)

# 5. Are central characters safer? Scene network, characters still in play one season later.
scene = nodes[nodes.kind == "scene"]
present = {s: set(scene[scene.season == s].character) for s in SEASONS}
died = dict(zip(deaths.character, deaths.season))
panel = []
for season in range(1, 8):
    t = scene[scene.season == season].copy()
    t = t[t.character.isin(present[season + 1]) & (t.character.map(died).fillna(99) > season)]
    t["dies_next"] = (t.character.map(died) == season + 1).astype(int)
    for m in MEASURES + BINARY:
        t[f"rank_{m}"] = t[m].rank(pct=True)
    panel.append(t)
panel = pd.concat(panel)
panel.to_csv(RESULTS / "survival_panel.csv", index=False)
rows = []
for m in MEASURES + BINARY:
    def gap(d):
        return panel[f"rank_{m}"][d == 0].mean() - panel[f"rank_{m}"][d == 1].mean()
    observed = gap(panel.dies_next.to_numpy())
    groups = [np.flatnonzero(panel.season == s) for s in range(1, 8)]
    values, null = panel.dies_next.to_numpy(), []
    for _ in range(N_PERM):
        shuffled = values.copy()
        for idx in groups:                       # shuffle inside each season only
            shuffled[idx] = rng.permutation(values[idx])
        null.append(gap(shuffled))
    rows.append((m, len(panel), int(values.sum()), observed, permutation_p(observed, null, True)))
pd.DataFrame(rows, columns=["measure", "cases", "deaths", "rank_gap", "p"]).to_csv(
    RESULTS / "survival_test.csv", index=False)
