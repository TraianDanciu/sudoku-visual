import numpy as np

def bkt(matrix, viz_lin, viz_col, viz_square):
    empty_count = sum([(matrix[i, j] == 0) for i in range(9) for j in range(9)])
    if empty_count == 0:
        return matrix.copy()

    min_candidates = float("inf")
    min_pos = None
    for i in range(9):
        for j in range(9):
            if matrix[i, j] == 0:
                candidate_count = ((viz_lin[i] == 0) & (viz_col[j] == 0) & (viz_square[i // 3, j // 3] == 0)).sum()
                if candidate_count < min_candidates:
                    min_candidates = candidate_count
                    min_pos = i, j

    i, j = min_pos
    candidates = (viz_lin[i] == 0) & (viz_col[j] == 0) & (viz_square[i // 3, j // 3] == 0)
    solved = None
    for val in range(1, 10):
        if candidates[val]:
            viz_lin[i, val] = 1
            viz_col[j, val] = 1
            viz_square[i // 3, j // 3, val] = 1
            matrix[i, j] = val

            small_solved = bkt(matrix, viz_lin, viz_col, viz_square)
            if not small_solved is None:
                if not solved is None:
                    raise SystemExit("Sudoku grid has multiple solutions")
                solved = small_solved

            viz_lin[i, val] = 0
            viz_col[j, val] = 0
            viz_square[i // 3, j // 3, val] = 0
            matrix[i, j] = 0

    return solved

def solve_sudoku(matrix):
    matrix = np.asarray(matrix)
    if matrix.shape != (9, 9):
        raise SystemExit(f"Expected a 9x9 Sudoku grid, got shape {matrix.shape}")
    for i in range(9):
        for j in range(9):
            if not matrix[i, j] in range(10):
                raise SystemExit(f"Expected an integer from 0 to 9 on line {i + 1}, column {j + 1}, got {matrix[i, j]}")
    
    viz_lin = np.zeros((9, 10))
    viz_col = np.zeros((9, 10))
    viz_square = np.zeros((3, 3, 10))
    for i in range(9):
        for j in range(9):
            if matrix[i, j] != 0:
                if viz_lin[i, matrix[i, j]]:
                    raise SystemExit(f"Invalid Sudoku grid: digit {matrix[i, j]} appears more than once in row {i + 1}")
                viz_lin[i, matrix[i, j]] = 1
                if viz_col[j, matrix[i, j]]:
                    raise SystemExit(f"Invalid Sudoku grid: digit {matrix[i, j]} appears more than once in column {j + 1}")
                viz_col[j, matrix[i, j]] = 1
                if viz_square[i // 3, j // 3, matrix[i, j]]:
                    raise SystemExit(f"Invalid Sudoku grid: digit {matrix[i, j]} appears more than once in the 3x3 box at "
                                     f"rows {i - (i % 3) + 1}-{i - (i % 3) + 3}, columns {j - (j % 3) + 1}-{j - (j % 3) + 3}")
                viz_square[i // 3, j // 3, matrix[i, j]] = 1

    solved = bkt(matrix.copy(), viz_lin, viz_col, viz_square)
    if solved is None:
        raise SystemExit("Sudoku grid has no solution")
    return solved

def main():
    matrix = []
    for i in range(9):
        try:
            matrix.append(list(map(int, input().split())))
        except EOFError:
            raise SystemExit(f"Expected 9 rows, got {i} before end of input") from None
        except ValueError:
            raise SystemExit(f"Expected integers on line {i + 1}") from None
        if len(matrix[i]) != 9:
            raise SystemExit(f"Expected 9 values on line {i + 1}, got {len(matrix[i])}")
    
    matrix = np.array(matrix)
    for i in range(9):
        for j in range(9):
            if not matrix[i, j] in range(10):
                raise SystemExit(f"Expected an integer from 0 to 9 on line {i + 1}, column {j + 1}, got {matrix[i, j]}")

    solved = solve_sudoku(matrix)
    for i in range(9):
        for j in range(9):
            print(solved[i, j], end = " ")
        print()

if __name__ == "__main__":
    main()
