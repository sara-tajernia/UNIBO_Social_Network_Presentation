"""Do the main results survive other reasonable choices?"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import KINDS, RESULTS, SEASONS, attributes, load_network

rows = []
attrs = attributes()


def modularity(g, weight="weight"):
    return max(nx.community.modularity(g, nx.community.louvain_communities(g, weight=weight, seed=s),
                                       weight=weight) for s in range(20))


def top(scores):
    return set(sorted(scores, key=scores.get, reverse=True)[:10])


def paths(g, distance):
    return {"betweenness": nx.betweenness_centrality(g, weight=distance),
            "closeness": nx.closeness_centrality(g, distance=distance)}


def add(kind, season, variant, main, other):
    """Rank correlation, shared top 10 and first name of a variant against the main version."""
    for measure in main:
        a, b = main[measure], other[measure]
        keys = sorted(set(a) & set(b))
        rows.append((kind, season, variant, f"{measure}_rho", spearmanr([a[k] for k in keys], [b[k] for k in keys])[0]))
        rows.append((kind, season, variant, f"{measure}_top10_shared", len(top(a) & top(b))))
        rows.append((kind, season, variant, f"{measure}_first", max(b, key=b.get)))


def weighted_assortativity(g, field):
    known = [n for n in g if n in attrs.index and isinstance(attrs.at[n, field], str)]
    codes = pd.factorize(attrs.loc[known, field])[0]
    e = np.eye(codes.max() + 1)[codes].T @ nx.to_numpy_array(g, nodelist=known) @ np.eye(codes.max() + 1)[codes]
    e /= e.sum()
    expected = (e.sum(0) * e.sum(1)).sum()
    return (np.trace(e) - expected) / (1 - expected)


for season in SEASONS:
    for kind in KINDS:
        g = load_network(kind, season)
        main = paths(g, "distance")
        # how the weight becomes a distance
        add(kind, season, "binary paths", main, paths(g, None))
        for *_, d in g.edges(data=True):
            d["root"] = d["weight"] ** -0.5
        add(kind, season, "distance 1/sqrt(w)", main, paths(g, "root"))
        # what would happen if the raw weight were read as a distance (strong ties = long): wrong on purpose
        add(kind, season, "WRONG: weight as distance", main, paths(g, "weight"))
        rows.append((kind, season, "unweighted", "modularity", modularity(g, None)))
        rows.append((kind, season, "weighted ties", "camp_assortativity", weighted_assortativity(g, "camp")))
        strong = nx.Graph([(a, b, d) for a, b, d in g.edges(data=True) if d["weight"] >= 2])
        rows.append((kind, season, "ties >= 2", "nodes_left", len(strong)))
        rows.append((kind, season, "ties >= 2", "modularity", modularity(strong)))
        add(kind, season, "ties >= 2", main, paths(strong, "distance"))
    # other weights for the scene network
    base = load_network("scene", season)
    main, strength = paths(base, "distance"), dict(base.degree(weight="weight"))
    for name, column in (("newman", "weight_newman"), ("seconds", "weight_seconds")):
        g = load_network("scene", season, weight=column)
        add("scene", season, name, main | {"strength": strength},
            paths(g, "distance") | {"strength": dict(g.degree(weight="weight"))})
        rows.append(("scene", season, name, "modularity", modularity(g)))
table = pd.DataFrame(rows, columns=["kind", "season", "variant", "statistic", "value"])
table.to_csv(RESULTS / "robustness.csv", index=False)
