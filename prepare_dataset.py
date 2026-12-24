import pandas as pd
from pathlib import Path
import cv2
from detect_grid import detect_grids

def extract_cells(warped):
    cells = []
    for row in range(9):
        for col in range(9):
            x = 50 * col
            y = 50 * row
            cells.append(warped[y + 5 : y + 45, x + 5 : x + 45])
    return cells

image_name = "sudoku3.png"
image_path = Path("input") / image_name

labels = pd.read_csv("dataset/labels.csv")
cell_columns = [f"cell_{index}" for index in range(81)]
required_columns = {"image", *cell_columns}
missing = required_columns.difference(labels.columns)
if missing:
    raise SystemExit(f"Missing columns in labels.csv: {", ".join(sorted(missing))}")
matching = labels.loc[labels["image"] == image_name, cell_columns]
if len(matching) != 1:
    raise SystemExit(f"Expected one label row for {image_name}, found {len(matching)}")
values = pd.to_numeric(matching.iloc[0], errors = "coerce")
if not values.isin(range(10)).all():
    raise SystemExit(f"Expected labels from 0 to 9 for {image_name}")
values = values.to_numpy(dtype = int)

gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise SystemExit(f"Could not read image: {image_path}")

grids = detect_grids(gray)
if len(grids) != 1:
    raise SystemExit(f"Expected one grid in {image_name}, found {len(grids)}")

_, warped = grids[0]
cells = extract_cells(warped)

output_dir = Path("output/cells") / image_path.stem
output_dir.mkdir(parents = True, exist_ok = True)

output = pd.DataFrame({
    "file": [f"cell_{index:02d}.png" for index in range(len(cells))],
    "label": values.tolist(),
    "source_image": image_name
})

for filename, cell in zip(output["file"], cells, strict = True):
    path = output_dir / filename
    if not cv2.imwrite(str(path), cell):
        raise SystemExit(f"Could not save cell: {path}")

output.to_csv(str(output_dir / "labels.csv"), index = False)