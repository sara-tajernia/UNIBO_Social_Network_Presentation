"""Figures of the report and the table of recurring top-10 characters."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import FIGURES, KINDS, RESULTS, SEASONS, attributes, load_network

BLUE, ORANGE, AQUA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#c3c2b7"
INK, SOFT = "#191919", "#555555"
COLOUR = {"interaction": BLUE, "scene": ORANGE}
MARKER = {"interaction": "o", "scene": "s"}
CAMPS = {"Stark": BLUE, "Lannister": ORANGE, "Night's Watch": AQUA, "Targaryen": VIOLET}
MEASURES = ["degree", "strength", "eigenvector", "closeness", "betweenness"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Tinos"],
                     "font.size": 9, "text.color": INK, "axes.edgecolor": "#b5b4ab", "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe5",
                     "axes.axisbelow": True, "pdf.fonttype": 42})
nodes = pd.read_csv(RESULTS / "node_measures.csv")
network = pd.read_csv(RESULTS / "network_measures.csv")
attrs = attributes()


def short(name):
    special = {"Eddard Stark": "Ned", "Petyr Baelish": "Littlefinger", "Lord Varys": "Varys",
               "Samwell Tarly": "Sam", "Khal Drogo": "Drogo", "Lady Crane": "Lady Crane"}
    return special.get(name, name.split()[0])


# ---- Figure 1: three seasons of the scene network ----
def draw(ax, season, labels=7):
    g = load_network("scene", season)
    parts = sorted(nx.connected_components(g), key=len, reverse=True)
    pos, cursor = {}, 0.0
    # Lay out every component on its own, then put them side by side in rows.
    boxes = []
    for part in parts:
        sub = g.subgraph(part)
        p = nx.kamada_kawai_layout(sub, weight=None) if len(sub) > 2 else nx.circular_layout(sub)
        size = np.sqrt(len(sub))
        xy = np.array([p[n] for n in sub])
        xy = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * size
        boxes.append((size, dict(zip(sub, xy))))
    big, others = boxes[0], boxes[1:]
    pos.update(big[1])
    x = 0.0
    for size, p in others:
        for n, (a, b) in p.items():
            pos[n] = np.array([a + x, b - size - 1.2])
        x += size + 1.0
    strength = dict(g.degree(weight="weight"))
    top = max(strength.values())
    widths = [0.25 + 1.6 * d["weight"] / max(w for *_, w in g.edges(data="weight")) for *_, d in g.edges(data=True)]
    nx.draw_networkx_edges(g, pos, ax=ax, width=widths, edge_color="#8b8a80", alpha=0.35)
    colours = [CAMPS.get(attrs.camp.get(n), GREY) for n in g]
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=[8 + 130 * strength[n] / top for n in g],
                           node_color=colours, edgecolors="white", linewidths=0.5)
    chosen = set(sorted(strength, key=strength.get, reverse=True)[:labels])
    for part in parts[1:4]:                       # name the leading figures of the separate islands
        chosen |= set(sorted((n for n in part if len(part) >= 5), key=strength.get, reverse=True)[:2])
    # Labels sit left and right of the drawing, with a thin line to their node.
    xs = [v[0] for v in pos.values()]
    ys = [v[1] for v in pos.values()]
    span, width, middle = np.ptp(ys), np.ptp(xs), np.median([pos[n][0] for n in chosen])
    for side in (-1, 1):
        group = sorted((n for n in chosen if (pos[n][0] >= middle) == (side == 1)), key=lambda n: pos[n][1])
        if not group:
            continue
        gap = 0.075 * span
        heights = [pos[n][1] for n in group]
        for _ in range(200):                      # push labels apart until they do not overlap
            for i in range(len(heights) - 1):
                miss = gap - (heights[i + 1] - heights[i])
                if miss > 0:
                    heights[i] -= miss / 2
                    heights[i + 1] += miss / 2
        edge = (max(xs) if side == 1 else min(xs)) + side * 0.03 * width
        for n, height in zip(group, heights):
            ax.annotate(short(n), xy=pos[n], xytext=(edge, height), fontsize=8, va="center",
                        ha="left" if side == 1 else "right",
                        arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.5, shrinkA=1, shrinkB=0))
    ax.set_title(f"Season {season}\n{len(g)} characters, {len(parts)} component" + "s" * (len(parts) > 1), fontsize=9)
    ax.axis("off")
    ax.margins(0.2, 0.04)


fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.7))
for ax, season in zip(axes, (1, 3, 8)):
    draw(ax, season)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in {**CAMPS, "other": GREY}.items()]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5, handletextpad=0.2)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.5)
fig.savefig(FIGURES / "networks.pdf")
fig.savefig(FIGURES / "networks.png", dpi=200)
plt.close(fig)

# ---- Figure 2: structure over the seasons ----
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.45))
panels = [("compactness", "Compactness"), ("modularity_unweighted", "Modularity (binary ties)"),
          ("main_share", "Share in largest component")]
for ax, (column, title) in zip(axes, panels):
    for kind in KINDS:
        t = network[network.kind == kind]
        ax.plot(t.season, t[column], color=COLOUR[kind], marker=MARKER[kind], ms=5, lw=1.8,
                mec="white", mew=0.8, label=KINDS[kind])
        if column == "modularity_unweighted":
            ax.plot(t.season, t.modularity_unweighted_null, color=COLOUR[kind], lw=1.2, ls=(0, (3, 2)))
    ax.set_title(title, fontsize=9.5)
    ax.set_xticks(list(SEASONS))
    ax.set_ylim(0, 1.05 if column == "main_share" else 0.9 if "mod" in column else 0.7)
    ax.set_xlabel("Season")
    ax.grid(axis="x", visible=False)
h, l = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color=SOFT, lw=1.2, ls=(0, (3, 2))))
l.append("Random networks, same degrees")
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(FIGURES / "structure.pdf")
fig.savefig(FIGURES / "structure.png", dpi=200)
plt.close(fig)

# ---- Figure 3: how often a character is in a top 10 ----
count = {}
for (kind, season), t in nodes.groupby(["kind", "season"]):
    for m in MEASURES:
        for name in t.nlargest(10, m).character:
            count.setdefault(name, dict.fromkeys(KINDS, 0))[kind] += 1
count = pd.DataFrame(count).T
count["total"] = count.sum(axis=1)
count = count.sort_values("total", ascending=False)
count.rename_axis("character").to_csv(RESULTS / "top10_counts.csv")
show = count.head(12)[::-1]
fig, ax = plt.subplots(figsize=(5.9, 3.1))
y = np.arange(len(show))
ax.hlines(y, show[["interaction", "scene"]].min(axis=1), show[["interaction", "scene"]].max(axis=1), color=GREY, lw=2)
for kind in KINDS:
    ax.scatter(show[kind], y, s=48, color=COLOUR[kind], marker=MARKER[kind], label=KINDS[kind], zorder=3,
               edgecolors="white", linewidths=1)
ax.set_yticks(y, show.index)
ax.tick_params(axis="y", colors=INK, length=0)
ax.set_xlim(0, 40)
ax.set_xlabel("Times in a top 10 (out of 40: 8 seasons × 5 measures)")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIGURES / "top10.pdf")
fig.savefig(FIGURES / "top10.png", dpi=200)
plt.close(fig)
print(count.head(12))
