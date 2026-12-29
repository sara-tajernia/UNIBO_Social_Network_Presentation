# Who Is Central in Game of Thrones? Character Networks over Eight Seasons

Project for the Network Analysis course, University of Bologna.
Mohammad Choupan, Sara Tajernia, Fateme Valipourpasha.

## Folders

- `report/`: the report. `report.tex` fills the course template and reads `tables/` and `figures/`, so the whole folder can be uploaded to Overleaf.
- `data/raw/`: the two original datasets, unchanged.
- `data/manual/`: our own coding. `name_map.csv` matches the names of the two datasets, `character_attributes.csv` has gender, house and political camp.
- `data/processed/`: cleaned data. `scene_bipartite.csv` (character, scene), one edge list per tie definition, deaths, and the log of removed appearances.
- `data/scene_check_sample.csv`: 30 random scenes to compare with the episodes. Not used in the report.
- `code/`: six numbered scripts, run in order. `common.py` holds the shared functions and the distance 1/weight used for the shortest paths. `check_weights.py` checks that every measure reads the weights in the right way.
- `results/`: all measures and tests as CSV.
- `gephi/`: the 16 networks as `.gexf`, with camp and gender on the nodes, and weight and distance (1/weight) on the ties.

## Run

    pip install -r requirements.txt
    sh run_all.sh
    cd report && latexmk -pdf report.tex

## Sources

- Andrew Beveridge, https://github.com/mathbeveridge/gameofthrones (commit 068e0af), CC BY-NC-SA 4.0
- Jeffrey Lancaster, https://github.com/jeffreylancaster/game-of-thrones (commit c142bfc), free to use with citation
