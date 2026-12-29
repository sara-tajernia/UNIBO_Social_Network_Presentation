"""Write the LaTeX tables of the report from the result files."""
import pandas as pd

from common import KINDS, PROCESSED, RESULTS, ROOT, SEASONS

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
nodes = pd.read_csv(RESULTS / "node_measures.csv")
net = pd.read_csv(RESULTS / "network_measures.csv").set_index(["kind", "season"])
homophily = pd.read_csv(RESULTS / "homophily.csv").set_index(["kind", "season", "attribute"])
ties = pd.read_csv(RESULTS / "tie_definition.csv").set_index("season")
bipartite = pd.read_csv(PROCESSED / "scene_bipartite.csv")
SHORT = {"Eddard Stark": "Ned", "Petyr Baelish": "Littlefinger", "Lord Varys": "Varys", "Samwell Tarly": "Sam"}


def save(name, spec, header, rows):
    body = [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


save("size", "crrrrrr", [r"& \multicolumn{2}{c}{Interaction} & \multicolumn{4}{c}{Scene} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
     r"Season & Characters & Ties & Scenes & Characters & Ties & Components \\"],
     [(s, net.nodes[("interaction", s)], net.edges[("interaction", s)],
       bipartite[bipartite.season == s].scene.nunique(), net.nodes[("scene", s)], net.edges[("scene", s)],
       net.components[("scene", s)]) for s in SEASONS])


def first(kind, season, measure):
    t = nodes[(nodes.kind == kind) & (nodes.season == season)]
    name = t.loc[t[measure].idxmax(), "character"]
    return SHORT.get(name, name.split()[0])


save("top", "clllllll", [r"& \multicolumn{3}{c}{Interaction} & \multicolumn{4}{c}{Scene} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
     r"Season & Strength & Betw. & Binary & Strength & Betw. & Binary & Key player \\"],
     [(s, *(first("interaction", s, m) for m in ("strength", "betweenness", "betweenness_binary")),
       *(first("scene", s, m) for m in ("strength", "betweenness", "betweenness_binary", "compactness_loss"))) for s in SEASONS])

f = "{:.2f}".format
save("structure", "crrrrrrrr", [r"& \multicolumn{4}{c}{Interaction} & \multicolumn{4}{c}{Scene} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     r"Season & $C$ & $\sigma$ & $\omega$ & $r_{camp}$ & $C$ & $\sigma$ & $\omega$ & $r_{camp}$ \\"],
     [(s, *(v for k in KINDS for v in (f(net.transitivity[(k, s)]), f(net.sigma[(k, s)]),
       f"${net.omega[(k, s)] + 0.0:.2f}$".replace("-0.00", "0.00"), f(homophily.r[(k, s, 'camp')])))) for s in SEASONS])

cols = ["rho_degree", "rho_strength", "rho_closeness", "rho_betweenness", "rho_eigenvector"]
save("definition", "crrrrrrr",
     [r"Season & Degree & Strength & Closeness & Betw. & Eigenv. & QAP $r$ & Jaccard \\"],
     [(s, *(f"${ties.at[s, c]:.2f}$" for c in cols), f(ties.at[s, "qap_r"]), f(ties.at[s, "jaccard"])) for s in SEASONS])
