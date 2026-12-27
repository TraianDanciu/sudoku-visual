import cv2
import torch
from torchvision.transforms import v2
from detect_grid import detect_grids, extract_cells
import numpy as np
from pathlib import Path

def build_cell_dataset(boards, attempts):
    policy = v2.Compose([
        v2.RandomAffine(degrees = 10, interpolation = v2.InterpolationMode.BILINEAR),
        v2.RandomPerspective(distortion_scale = 0.3, p = 0.5),
        v2.ColorJitter(brightness = 0.4, contrast = 0.4)
    ])

    cell_columns = [f"cell_{i}" for i in range(81)]

    cells = []
    labels = []
    for index, row in boards.iterrows():
        image_path = Path(__file__).resolve().parent / "dataset" / "images" / row["image"]
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        cell_labels = row[cell_columns].to_numpy()
        grids = detect_grids(image)
        if len(grids) != 1:
            raise SystemExit(f"Expected one grid in image {row["image"]}, found {len(grids)}")
        cells.extend(extract_cells(grids[0][1]))
        labels.extend(cell_labels)
        image_tensor = torch.tensor(image).unsqueeze(0)
        for i in range(attempts):
            new_image_tensor = policy(image_tensor)
            new_image = new_image_tensor.squeeze(0).numpy()
            grids = detect_grids(new_image)
            if len(grids) == 1:
                cells.extend(extract_cells(grids[0][1]))
                labels.extend(cell_labels)

    X = torch.tensor(np.array(cells), dtype = torch.float32).unsqueeze(1) / 255
    y = torch.tensor(np.array(labels))
    return X, y
