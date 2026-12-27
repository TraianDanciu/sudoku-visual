import cv2
import numpy as np
from detect_grid import grid_perspective_transform

def draw_digit_mask(initial_grid, solved_grid):
    initial_grid = np.asarray(initial_grid)
    solved_grid = np.asarray(solved_grid)
    if initial_grid.shape != (9, 9) or solved_grid.shape != (9, 9):
        raise SystemExit("Expected two 9x9 Sudoku grids.")
    if not np.all(np.isin(initial_grid, range(10))):
        raise SystemExit("Initial grid must contain digits from 0 to 9.")
    if not np.all(np.isin(solved_grid, range(1, 10))):
        raise SystemExit("Solved grid must contain digits from 1 to 9.")

    given_cells = initial_grid != 0
    if np.any(initial_grid[given_cells] != solved_grid[given_cells]):
        raise SystemExit("Solved grid does not match the original clues.")

    mask = np.zeros((450, 450), dtype = np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1 # 50 / 50 = 1
    thickness = 2
    for row, col in np.argwhere(~given_cells):
        digit = str(solved_grid[row, col])
        center_x = int(col) * 50 + 25
        center_y = int(row) * 50 + 25
        (text_width, text_height), _ = cv2.getTextSize(digit, font, font_scale, thickness)
        origin = (center_x - text_width // 2, center_y + text_height // 2)
        cv2.putText(mask, digit, origin, font, font_scale, 255, thickness, cv2.LINE_AA)

    return mask

def draw_sudoku_solutions(image, grids):
    if image is None:
        raise SystemExit("Could not read the input image.")

    result = image.copy()
    height, width = image.shape[:2]

    for polygon, initial_grid, solved_grid in grids:
        mask = draw_digit_mask(initial_grid, solved_grid)
        image_to_grid = grid_perspective_transform(polygon)

        projected_mask = cv2.warpPerspective(mask, image_to_grid, (width, height),
                                             flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        covered_pixels = projected_mask > 0
        opacity = projected_mask[covered_pixels].astype(np.float32) / 255
        opacity = opacity[:, None]
        original_pixels = result[covered_pixels]
        green = np.asarray((64, 128, 0), dtype = np.float32)
        blended_pixels = original_pixels * (1 - opacity) + green * opacity
        result[covered_pixels] = np.rint(blended_pixels).astype(result.dtype)

    return result