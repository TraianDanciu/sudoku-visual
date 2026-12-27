# Sudoku Visual

Sudoku Visual detects Sudoku grids in an image, recognizes the digits with a trained model, and solves each grid that has exactly one solution. The overlay renderer projects the missing digits back onto the original image, preserving the given clues.

The web app is hosted on Vercel. [Open Sudoku Visual](https://sudoku-visual-psi.vercel.app/).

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

## Web interface

If you already installed the CLI and training dependencies from `requirements.txt`, run `python web_local.py` in that environment. For a fresh web-only environment with Python 3.12, use `requirements-web.txt`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python web_local.py
```

Open [localhost:8000](http://127.0.0.1:8000). You can upload a JPG, PNG or WebP, or use the built-in example. The site marks grids that need attention in red, allows you to correct the detected digits, and offers the annotated image as a PNG. Photos are processed in memory and aren't retained by the application.

The web API uses OpenCV to run the included ONNX export of the same model used by the CLI. After changing the trained weights, install the training requirements and `onnx`, then run `python -m models.export_onnx` to update the web model.

### Vercel deployment

The Vercel deployment uses `requirements-web.txt` for its Python runtime. The staging script copies it to the deployment directory as `requirements.txt`, alongside the web assets and API. To redeploy:

```bash
staging_dir="$(mktemp -d)/sudoku-visual"
sh scripts/stage-vercel.sh "$staging_dir"
cd "$staging_dir"
vercel login
vercel link --project sudoku-visual
vercel deploy --prod
```

Share the production domain printed by Vercel for testing. Open it in a fresh browser session to confirm visitors can use the solver without signing in.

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

## License

The project's source code and documentation are available under the [MIT License](LICENSE).

Dataset files, trained model weights, and demo images require separate permissions. The bundled Figtree font is distributed under the [SIL Open Font License](public/fonts/OFL.txt).
