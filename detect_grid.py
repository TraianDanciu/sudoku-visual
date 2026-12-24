import sys
import cv2

input_path, output_path = sys.argv[1:]
image = cv2.imread(input_path)
if image is None:
    raise SystemExit(f"Could not read image: {input_path}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
sorted_contours = sorted(contours, key = cv2.contourArea, reverse = True)

grid = None
for i in range(len(sorted_contours)):
    contour = sorted_contours[i]
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    _, _, width, height = cv2.boundingRect(polygon)
    if len(polygon) == 4 and cv2.isContourConvex(polygon) and min(width, height) / max(width, height) >= 0.9:
        grid = contour
        break

if grid is None:
    raise SystemExit("Could not find the Sudoku grid")

result = image.copy()
cv2.polylines(result, [grid], isClosed = True, color = (0, 255, 0), thickness = 3)

if not cv2.imwrite(output_path, result):
    raise SystemExit(f"Could not save image: {output_path}")