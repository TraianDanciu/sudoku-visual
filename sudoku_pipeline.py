from dataclasses import dataclass

from draw_sudoku_solutions import draw_sudoku_solutions
from sudoku_solver import SudokuSolutionError, solve_sudoku


@dataclass
class GridResult:
    index: int
    corners: list
    clues: list
    solution: list | None
    error: str | None


def solve_grids(recognized, edits=None):
    edits = edits or {}
    results = []
    for index, (recognized_clues, corners) in enumerate(recognized, start=1):
        clues = edits.get(index, recognized_clues)
        try:
            solution = solve_sudoku(clues)
        except SudokuSolutionError as error:
            results.append(GridResult(index, corners, clues, None, str(error)))
        else:
            results.append(GridResult(index, corners, clues, solution, None))
    return results


def render_grids(image, results):
    solved = [(grid.corners, grid.clues, grid.solution) for grid in results if grid.solution is not None]
    failed = [(grid.index, grid.corners) for grid in results if grid.error is not None]
    return draw_sudoku_solutions(image, solved, failed)
