import cv2
from recognize_sudoku import recognize_sudokus
from sudoku_pipeline import render_grids, solve_grids
import sys

def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 main.py INPUT_PATH OUTPUT_PATH")

    input_path, output_path = sys.argv[1:]

    image = cv2.imread(input_path)
    if image is None:
        raise SystemExit(f"Could not read image: {input_path}")

    grids = recognize_sudokus(image)
    if not grids:
        raise SystemExit("Could not find any Sudoku grid")

    results = solve_grids(grids)
    for grid in results:
        if grid.error is not None:
            print(f"Grid {grid.index}: {grid.error}", file=sys.stderr)

    result = render_grids(image, results)

    try:
        saved = cv2.imwrite(output_path, result)
    except cv2.error as error:
        raise SystemExit(f"Could not save image: {output_path}") from None
    
    if not saved:
        raise SystemExit(f"Could not save image: {output_path}")

if __name__ == "__main__":
    main()
