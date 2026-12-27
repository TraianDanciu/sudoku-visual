# Sudoku Visual

Sudoku Visual detects Sudoku grids in an image, recognizes the digits with a trained model, and solves each grid that has exactly one solution. The overlay renderer projects the missing digits back onto the original image, preserving the given clues.

## Setup

Use Python 3.12. From the repository root on Linux or macOS, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p input output
```

The digit recognizer runs on the CPU and uses the included weights at `models/best_weights.pt`. Put your own Sudoku image at `input/sudoku.png`. Git ignores the `input/` and `output/` directories.

## Run the available tools

Draw outlines around the detected grids:

```bash
python detect_grid.py input/sudoku.png output/sudoku-outline.png
```

Print the recognized digits and corner coordinates for each grid:

```bash
python recognize_sudoku.py input/sudoku.png
```

To solve a grid from text, run `python sudoku_solver.py` and enter nine rows of nine space-separated integers. Use `0` for blank cells. The solver prints the solution or reports an invalid grid, no solution, or multiple solutions.

## Image-to-image pipeline

The pipeline command takes the input and output image paths:

```bash
python3 main.py input/sudoku.png output/sudoku-solved.png
```

The command saves one image with the missing digits filled in for grids with a unique solution. Based on the recognized digits, grids outlined in red have no solution or more than one solution. Match the label on each red outline, such as `Grid 2`, to the reason printed in the terminal. Grid numbers follow detection order.

## Project files

| File | Purpose |
| --- | --- |
| [detect_grid.py](detect_grid.py) | Finds grid corners and extracts cells from perspective-corrected grids. |
| [recognize_sudoku.py](recognize_sudoku.py) | Returns a 9×9 digit matrix and corner coordinates for each detected grid. |
| [sudoku_solver.py](sudoku_solver.py) | Validates the clues and finds a unique solution. |
| [draw_sudoku_solutions.py](draw_sudoku_solutions.py) | Draws solved digits in the originally blank cells and outlines grids without a unique solution in red. |
| [train_cnn.py](train_cnn.py) | Defines and trains the digit recognition model. The training images are in [dataset/images/](dataset/images/), with labels in [dataset/labels.csv](dataset/labels.csv). |
