# Who Is Central in Game of Thrones? Character Networks over Eight Seasons

Project for the Network Analysis course, University of Bologna.
Mohammad Choupan, Sara Tajernia, Fateme Valipourpasha.

## Folders

- `report/`: the report. `report.tex` fills the course template and reads `tables/` and `figures/`, so the whole folder can be uploaded to Overleaf.
- `data/raw/`: the two original datasets, unchanged.
- `data/manual/`: coding made with an AI tool (Claude), to be checked by the group. `name_map.csv` matches the names of the two datasets, `character_attributes.csv` has gender, house and political camp.
- `data/processed/`: cleaned data. `scene_bipartite.csv` (character, scene), one edge list per tie definition, deaths, and the log of removed appearances.
- `data/camp_check_sample.csv` and `data/name_check_sample.csv`: 40 camps and 40 name matches to check by hand, because these tables were made with an AI tool.
- `data/scene_check_sample.csv`: 30 random scenes to compare with the episodes. Not used in the report.
- `code/`: seven numbered scripts, run in order. `common.py` holds the shared functions and the distance 1/weight used for the shortest paths. `check_weights.py` checks that every measure reads the weights in the right way.
- `results/`: all measures and tests as CSV. `07_slide_measures.py` writes the degree distribution, structural equivalence, the movement test and the variants of the top 10 count.
- `gephi/`: the 16 networks as `.gexf`, with camp and gender on the nodes, and weight and distance (1/weight) on the ties.

## Run

    pip install -r requirements.txt
    sh run_all.sh
    cd report && latexmk -pdf report.tex

## Sources

- Andrew Beveridge, https://github.com/mathbeveridge/gameofthrones (commit 068e0af), CC BY-NC-SA 4.0
- Jeffrey Lancaster, https://github.com/jeffreylancaster/game-of-thrones (commit c142bfc), free to use with citation
