import cv2
from recognize_sudoku import recognize_sudokus
from sudoku_solver import SudokuSolutionError, solve_sudoku
from draw_sudoku_solutions import draw_sudoku_solutions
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

    solved_grids = []
    failed_grids = []
    for index, (matrix, corners) in enumerate(grids, start = 1):
        try:
            solved_matrix = solve_sudoku(matrix)
        except SudokuSolutionError as error:
            print(f"Grid {index}: {error}", file = sys.stderr)
            failed_grids.append((index, corners))
            continue

        solved_grids.append((corners, matrix, solved_matrix))

    result = draw_sudoku_solutions(image, solved_grids, failed_grids)

    try:
        saved = cv2.imwrite(output_path, result)
    except cv2.error as error:
        raise SystemExit(f"Could not save image: {output_path}") from None
    
    if not saved:
        raise SystemExit(f"Could not save image: {output_path}")

if __name__ == "__main__":
    main()
