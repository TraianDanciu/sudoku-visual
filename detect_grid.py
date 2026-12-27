import sys
import cv2
import numpy as np

def grid_perspective_transform(polygon):
    corners = np.asarray(polygon, dtype = np.float32).reshape(4, 2).astype(np.float32)
    center = corners.mean(axis = 0)
    offsets = corners - center
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    corners = corners[np.argsort(angles)]
    # Match the clockwise edges to right, down, left, up before warping.
    edges = np.roll(corners, -1, axis=0) - corners
    directions = edges / np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1e-6)
    target_directions = np.float32([[1, 0], [0, 1], [-1, 0], [0, -1]])
    start = max(range(4), key=lambda index: np.sum(np.roll(directions, -index, axis=0) * target_directions))
    corners = np.roll(corners, -start, axis=0)
    size = 450
    target = np.float32([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ])
    return cv2.getPerspectiveTransform(corners, target)

def warp_candidate(gray, polygon):
    matrix = grid_perspective_transform(polygon)
    return cv2.warpPerspective(gray, matrix, (450, 450))

def count_separators(coverage):
    count = 0
    for pos in range(50, 450, 50):
        if coverage[pos - 8 : pos + 9].max() >= 0.5:
            count += 1
    return count

def score_grid(warped):
    mask = cv2.adaptiveThreshold(warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
    horizontal_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    vertical_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    horizontal_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, horizontal_close)
    vertical_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vertical_close)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (90, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 90))
    horizontal = cv2.morphologyEx(horizontal_mask, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(vertical_mask, cv2.MORPH_OPEN, vertical_kernel)
    row_coverage = (horizontal > 0).astype(np.float32).mean(axis = 1)
    col_coverage = (vertical > 0).astype(np.float32).mean(axis = 0)
    rows = count_separators(row_coverage)
    cols = count_separators(col_coverage)
    return rows, cols

def detect_grids_from_mask(gray, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sorted_contours = sorted(contours, key = cv2.contourArea, reverse = True)

    candidates = []
    min_area = 0.02 * gray.size
    for i in range(len(sorted_contours)):
        contour = sorted_contours[i]
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        area = cv2.contourArea(contour)
        if len(polygon) == 4 and cv2.isContourConvex(polygon) and area >= min_area:
            candidates.append(polygon)

    valid_grids = []
    for index, polygon in enumerate(candidates):
        warped = warp_candidate(gray, polygon)
        rows, cols = score_grid(warped)
        score = rows + cols
        if rows >= 6 and cols >= 6:
            valid_grids.append((polygon, warped))

    return valid_grids

def same_grid(first, second):
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
    return intersection >= 0.9 * union

def detect_grids(gray):
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
    grids = detect_grids_from_mask(gray, mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    for polygon, warped in detect_grids_from_mask(gray, closed_mask):
        if not any(same_grid(polygon, existing) for existing, _ in grids):
            grids.append((polygon, warped))
    return grids

def extract_cells(warped):
    cells = []
    for row in range(9):
        for col in range(9):
            x = 50 * col
            y = 50 * row
            cells.append(warped[y + 5 : y + 45, x + 5 : x + 45])
    return cells

def main():
    input_path, output_path = sys.argv[1:]
    image = cv2.imread(input_path)
    if image is None:
        raise SystemExit(f"Could not read image: {input_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grids = detect_grids(gray)
    if not grids:
        raise SystemExit("Could not find the Sudoku grid")

    result = image.copy()
    polygons = [polygon for polygon, warped in grids]
    cv2.polylines(result, polygons, True, (0, 255, 0), 3)

    if not cv2.imwrite(output_path, result):
        raise SystemExit(f"Could not save image: {output_path}")

if __name__ == "__main__":
    main()