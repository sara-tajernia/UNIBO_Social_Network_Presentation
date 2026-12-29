"""Build the two sets of season networks from the raw files.

interaction: edge lists by Andrew Beveridge (talking, appearing or being mentioned together).
scene:       bipartite character-scene lists from Jeffrey Lancaster's episodes.json, projected
             onto the characters (weight = number of scenes two characters share).
"""
import json
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx
import pandas as pd

from common import GEPHI, KINDS, MANUAL, PROCESSED, RAW, SEASONS, attributes, load_network

attrs = attributes()
animals = set(attrs.index[attrs.kind == "animal"])


def seconds(clock):
    h, m, s = (int(x) for x in clock.split(":"))
    return 3600 * h + 60 * m + s


# ---------- scene data ----------
episodes = json.load(open(RAW / "lancaster" / "episodes.json"))["episodes"]
# Corrections found while checking who "comes back" after dying in the data.
VISIONS = {"S4E02-034"}                       # Bran's vision through the weirwood, not flagged
DISGUISES = {("S7E01-001", "Walder Frey"): "Arya Stark",
             ("S7E01-002", "Walder Frey"): "Arya Stark"}
incidence, log, death, dead = [], [], {}, set()
for episode in episodes:
    season, number = episode["seasonNum"], episode["episodeNum"]
    for index, scene in enumerate(episode["scenes"]):
        scene_id = f"S{season}E{number:02d}-{index + 1:03d}"
        length = seconds(scene["sceneEnd"]) - seconds(scene["sceneStart"])
        vision = bool(scene.get("flashback") or scene.get("greensight")
                      or scene_id in VISIONS)
        dropped = Counter()
        people = {}
        for c in scene["characters"]:
            name = DISGUISES.get((scene_id, c["name"]), c["name"])
            people[name] = {**c, "name": name}
        for person in people.values():
            name, is_dead = person["name"], person.get("alive") is False
            if vision:
                dropped["vision"] += 1
                continue
            if name in animals:
                dropped["animal"] += 1
                continue
            if is_dead and name in dead:          # only the body is in the scene
                dropped["corpse"] += 1
                continue
            if is_dead:                            # the scene in which the character dies
                dead.add(name)
                death[name] = (season, number, scene_id, person.get("mannerOfDeath"))
            elif name in dead:                     # came back (e.g. Jon Snow)
                dead.discard(name)
                death.pop(name, None)
            incidence.append((season, number, scene_id, name, length))
        log.append((season, scene_id, len(scene["characters"]), vision, length,
                    dropped["vision"], dropped["animal"], dropped["corpse"]))

incidence = pd.DataFrame(incidence, columns=["season", "episode", "scene", "character", "seconds"])
incidence.to_csv(PROCESSED / "scene_bipartite.csv", index=False)
log = pd.DataFrame(log, columns=["season", "scene", "listed", "vision", "seconds",
                                 "dropped_vision", "dropped_animal", "dropped_corpse"])
log.to_csv(PROCESSED / "scene_log.csv", index=False)
death["Three-Eyed Raven"] = (6, 5, "S6E05", "Killed inside a vision scene")
pd.DataFrame([(k, *v) for k, v in death.items()],
             columns=["character", "season", "episode", "scene", "how"]
             ).to_csv(PROCESSED / "deaths.csv", index=False)

shared, newman, time = defaultdict(int), defaultdict(float), defaultdict(int)
for (season, scene), group in incidence.groupby(["season", "scene"]):
    people = sorted(group.character)
    for a, b in combinations(people, 2):
        shared[season, a, b] += 1
        newman[season, a, b] += 1 / (len(people) - 1)
        time[season, a, b] += int(group.seconds.iloc[0])
scene_edges = pd.DataFrame(
    [(s, a, b, w, round(newman[s, a, b], 4), max(time[s, a, b], 1)) for (s, a, b), w in shared.items()],
    columns=["season", "source", "target", "weight", "weight_newman", "weight_seconds"])
scene_edges.sort_values(["season", "weight"], ascending=[True, False]).to_csv(
    PROCESSED / "scene_edges.csv", index=False)

# ---------- interaction data ----------
names = pd.read_csv(MANUAL / "name_map.csv", keep_default_na=False)
to_scene_name = {r.interaction_id: r.scene_name or r.interaction_label for r in names.itertuples()}
clash = names[(names.scene_name == "") & names.interaction_label.isin(set(incidence.character))]
to_scene_name.update({i: i.replace("_", " ").title() for i in clash.interaction_id})
label_count = Counter(to_scene_name.values())
rows = defaultdict(int)
raw_rows = 0
for season in SEASONS:
    table = pd.read_csv(RAW / "beveridge" / f"got-s{season}-edges.csv", encoding="utf-8-sig")
    raw_rows += len(table)
    ids = set(table.Source) | set(table.Target)
    assert len({to_scene_name[i] for i in ids}) == len(ids), "two ids share a name"
    for r in table.itertuples():
        pair = tuple(sorted((to_scene_name[r.Source], to_scene_name[r.Target])))
        rows[(season, *pair)] += r.Weight      # repeated pairs are summed
interaction = pd.DataFrame([(*k, w) for k, w in rows.items()],
                           columns=["season", "source", "target", "weight"])
interaction.to_csv(PROCESSED / "interaction_edges.csv", index=False)

# ---------- Gephi files and a short report ----------
for kind in KINDS:
    for season in SEASONS:
        g = load_network(kind, season)
        for node in g:
            known = node in attrs.index
            for field, empty in (("gender", "unknown"), ("camp", "other")):
                value = attrs.at[node, field] if known else None
                g.nodes[node][field] = value if isinstance(value, str) else empty
        for _, _, tie in g.edges(data=True):
            tie["distance"] = 1 / tie["weight"]
        nx.write_gexf(g, GEPHI / f"{kind}_s{season}.gexf")
print("raw interaction rows", raw_rows, "-> edges", len(interaction))
print("scenes", len(log), "visions", int(log.vision.sum()), "empty", int((log.listed == 0).sum()))
print("dropped appearances", log.filter(like="dropped").sum().to_dict())
print(incidence.groupby("season").agg(scenes=("scene", "nunique"), people=("character", "nunique")))
print("deaths", len(death))
