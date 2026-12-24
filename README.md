# Sudoku Visual

The first experiment takes a screenshot of a Sudoku puzzle and saves a copy with the grid outline drawn over it.

## Set up Python and OpenCV

From the project directory on Linux or macOS, with Python 3 installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import cv2; print(cv2.__version__)'
```

## Run the experiment

Save your implementation as `detect_grid.py` in the project root. Have it accept two positional arguments: the input screenshot path and the output image path.

Create the image directories and put a screenshot at `input/sudoku.png`:

```bash
mkdir -p input output
```

Once the script is implemented, run it from the project root with the virtual environment active:

```bash
python detect_grid.py input/sudoku.png output/sudoku-outline.png
```

Open `output/sudoku-outline.png` to check the overlay. Git ignores the `input/` and `output/` directories.

## Git workflow

Use `experiment/grid-outline` for the first experiment. Push your commits to that branch and open a pull request targeting `main` when the experiment is ready.
