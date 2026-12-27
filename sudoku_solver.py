import numpy as np

FULL_MASK = (1 << 10) - 2

class SudokuSolutionError(SystemExit):
    """The Sudoku grid does not have exactly one solution."""

def set_digit(matrix, i, j, digit, viz_lin, viz_col, viz_square):
    if viz_lin[i] & (1 << digit) != 0 or viz_col[j] & (1 << digit) != 0 or viz_square[i // 3][j // 3] & (1 << digit) != 0:
        return False
    viz_lin[i] |= (1 << digit)
    viz_col[j] |= (1 << digit)
    viz_square[i // 3][j // 3] |= (1 << digit)
    matrix[i][j] = digit
    return True

def apply_forced_moves(matrix, viz_lin, viz_col, viz_square):
    found_move = True
    while found_move:
        found_move = False
        for i in range(9):
            if viz_lin[i].bit_count() == 8:
                digit = (FULL_MASK ^ viz_lin[i]).bit_length() - 1
                for j in range(9):
                    if matrix[i][j] == 0:
                        if not set_digit(matrix, i, j, digit, viz_lin, viz_col, viz_square):
                            return False
                found_move = True
        for j in range(9):
            if viz_col[j].bit_count() == 8:
                digit = (FULL_MASK ^ viz_col[j]).bit_length() - 1
                for i in range(9):
                    if matrix[i][j] == 0:
                        if not set_digit(matrix, i, j, digit, viz_lin, viz_col, viz_square):
                            return False
                found_move = True
        for i in range(3):
            for j in range(3):
                if viz_square[i][j].bit_count() == 8:
                    digit = (FULL_MASK ^ viz_square[i][j]).bit_length() - 1
                    for l in range(3):
                        for c in range(3):
                            if matrix[3 * i + l][3 * j + c] == 0:
                                if not set_digit(matrix, 3 * i + l, 3 * j + c, digit, viz_lin, viz_col, viz_square):
                                    return False
                    found_move = True
    return True

def bkt(matrix, viz_lin, viz_col, viz_square):
    matrix = [row.copy() for row in matrix]
    viz_lin = viz_lin.copy()
    viz_col = viz_col.copy()
    viz_square = [row.copy() for row in viz_square]
    empty_count = sum([(matrix[i][j] == 0) for i in range(9) for j in range(9)])
    if empty_count == 0:
        return matrix
    if not apply_forced_moves(matrix, viz_lin, viz_col, viz_square):
        return None
    empty_count = sum([(matrix[i][j] == 0) for i in range(9) for j in range(9)])
    if empty_count == 0:
        return matrix

    min_candidates = float("inf")
    min_pos = None
    for i in range(9):
        for j in range(9):
            if matrix[i][j] == 0:
                candidate_count = (FULL_MASK ^ (viz_lin[i] | viz_col[j] | viz_square[i // 3][j // 3])).bit_count()
                if candidate_count < min_candidates:
                    min_candidates = candidate_count
                    min_pos = i, j

    i, j = min_pos
    solved = None
    mask = FULL_MASK ^ (viz_lin[i] | viz_col[j] | viz_square[i // 3][j // 3])
    while mask:
        bit = mask & -mask
        digit = bit.bit_length() - 1
        mask ^= bit

        viz_lin[i] ^= (1 << digit)
        viz_col[j] ^= (1 << digit)
        viz_square[i // 3][j // 3] ^= (1 << digit)
        matrix[i][j] = digit

        small_solved = bkt(matrix, viz_lin, viz_col, viz_square)
        if not small_solved is None:
            if not solved is None:
                raise SudokuSolutionError("Sudoku grid has multiple solutions")
            solved = small_solved

        viz_lin[i] ^= (1 << digit)
        viz_col[j] ^= (1 << digit)
        viz_square[i // 3][j // 3] ^= (1 << digit)
        matrix[i][j] = 0

    return solved

def solve_sudoku(matrix):
    matrix = np.asarray(matrix)
    if matrix.shape != (9, 9):
        raise SystemExit(f"Expected a 9x9 Sudoku grid, got shape {matrix.shape}")
    matrix = matrix.tolist()
    for i in range(9):
        for j in range(9):
            if not matrix[i][j] in range(10) or not type(matrix[i][j]) is int:
                raise SystemExit(f"Expected an integer from 0 to 9 on line {i + 1}, column {j + 1}, got {matrix[i][j]}")
    
    viz_lin = [0] * 9
    viz_col = [0] * 9
    viz_square = [[0] * 3 for _ in range(3)]
    for i in range(9):
        for j in range(9):
            if matrix[i][j] != 0:
                if viz_lin[i] & (1 << matrix[i][j]) != 0:
                    raise SudokuSolutionError(f"Invalid Sudoku grid: digit {matrix[i][j]} appears more than once in row {i + 1}")
                viz_lin[i] |= (1 << matrix[i][j])
                if viz_col[j] & (1 << matrix[i][j]) != 0:
                    raise SudokuSolutionError(f"Invalid Sudoku grid: digit {matrix[i][j]} appears more than once in column {j + 1}")
                viz_col[j] |= (1 << matrix[i][j])
                if viz_square[i // 3][j // 3] & (1 << matrix[i][j]) != 0:
                    raise SudokuSolutionError(
                        f"Invalid Sudoku grid: digit {matrix[i][j]} appears more than once in the 3x3 box at "
                        f"rows {i - (i % 3) + 1}-{i - (i % 3) + 3}, columns {j - (j % 3) + 1}-{j - (j % 3) + 3}"
                    )
                viz_square[i // 3][j // 3] |= (1 << matrix[i][j])

    solved = bkt(matrix, viz_lin, viz_col, viz_square)
    if solved is None:
        raise SudokuSolutionError("Sudoku grid has no solution")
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
            if not matrix[i][j] in range(10):
                raise SystemExit(f"Expected an integer from 0 to 9 on line {i + 1}, column {j + 1}, got {matrix[i][j]}")

    solved = solve_sudoku(matrix)
    for i in range(9):
        for j in range(9):
            print(solved[i][j], end = " ")
        print()

if __name__ == "__main__":
    main()
