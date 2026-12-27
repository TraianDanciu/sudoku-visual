#!/bin/sh
# Stage only the public assets and the API's runtime files.
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: sh scripts/stage-vercel.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi

destination=$1
case "$destination" in
    /*) ;;
    *) destination="$PWD/$destination" ;;
esac
mkdir -p "$destination"
if [ -n "$(ls -A "$destination")" ]; then
    echo "Choose an empty staging directory." >&2
    exit 2
fi

cd "$(dirname "$0")/.."
mkdir -p "$destination/api" "$destination/models"
cp -R public "$destination/"
cp vercel.json .python-version detect_grid.py draw_sudoku_solutions.py \
    recognize_sudoku.py sudoku_pipeline.py sudoku_solver.py "$destination/"
cp requirements-web.txt "$destination/requirements.txt"
cp api/solve.py "$destination/api/"
cp models/best_weights.onnx "$destination/models/"
