#!/bin/sh
# Rebuilds every result, figure and table from the raw data (about 2 minutes).
set -e
cd "$(dirname "$0")/code"
for script in 01_build_networks check_weights 02_measures 03_tests 04_robustness 05_figures 06_tables 07_slide_measures; do
    echo "== $script"
    python3 "$script.py"
done
