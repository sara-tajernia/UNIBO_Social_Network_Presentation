"""Do the main results survive other reasonable choices?"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import KINDS, PROCESSED, RESULTS, SEASONS, load_network, permutation_p

rows = []


def modularity(g, weight="weight"):
    return max(nx.community.modularity(g, nx.community.louvain_communities(g, weight=weight, seed=s),
                                       weight=weight) for s in range(20))


for season in SEASONS:
    base = load_network("scene", season)
    between = nx.betweenness_centrality(base)
    strength = dict(base.degree(weight="weight"))
    for name, column in (("newman", "weight_newman"), ("seconds", "weight_seconds")):
        g = load_network("scene", season, weight=column)
        s = dict(g.degree(weight="weight"))
        keys = sorted(base)
        rows.append(("scene", season, name, "strength_rho", spearmanr([strength[k] for k in keys], [s[k] for k in keys])[0]))
        rows.append(("scene", season, name, "modularity", modularity(g)))
    for kind in KINDS:
        g = load_network(kind, season)
        full = nx.betweenness_centrality(g)
        weighted = nx.betweenness_centrality(g, weight="distance")
        keys = sorted(g)
        rows.append((kind, season, "unweighted", "modularity", modularity(g, None)))
        rows.append((kind, season, "weighted distance", "betweenness_rho", spearmanr([full[k] for k in keys], [weighted[k] for k in keys])[0]))
        rows.append((kind, season, "weighted distance", "top_betweenness", max(weighted, key=weighted.get)))
        strong = nx.Graph([(a, b, d) for a, b, d in g.edges(data=True) if d["weight"] >= 2])
        b2 = nx.betweenness_centrality(strong)
        top = lambda d: set(sorted(d, key=d.get, reverse=True)[:10])
        rows.append((kind, season, "ties >= 2", "nodes_left", len(strong)))
        rows.append((kind, season, "ties >= 2", "top10_betweenness_shared", len(top(full) & top(b2))))
        rows.append((kind, season, "ties >= 2", "top_betweenness", max(b2, key=b2.get)))
        rows.append((kind, season, "ties >= 2", "modularity", modularity(strong)))
table = pd.DataFrame(rows, columns=["kind", "season", "variant", "statistic", "value"])
table.to_csv(RESULTS / "robustness.csv", index=False)
