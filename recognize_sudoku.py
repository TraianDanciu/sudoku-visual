from detect_grid import detect_grids, extract_cells
import numpy as np
import cv2
import sys
from pathlib import Path

def load_model():
    import torch
    from train_cnn import CNN

    model = CNN()
    weights_path = Path(__file__).resolve().parent / "models" / "best_weights.pt"
    weights = torch.load(weights_path, map_location = "cpu", weights_only = True)
    model.load_state_dict(weights)
    model.eval()
    return model

def predict_matrix(model, warped):
    import torch

    cells = np.stack(extract_cells(warped))
    cells_tensor = torch.tensor(cells, dtype = torch.float32).unsqueeze(1) / 255
    with torch.no_grad():
        logits = model(cells_tensor)
        predictions = logits.argmax(dim = 1)
    return predictions.reshape(9, 9).tolist()

def recognize_sudokus(image, *, predict=None):
    if image is None:
        raise SystemExit("Could not read the input image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grids = detect_grids(gray)
    if not grids:
        return []

    if predict is None:
        model = load_model()

        def predict(warped):
            return predict_matrix(model, warped)

    results = []
    for polygon, warped in grids:
        matrix = predict(warped)
        results.append((matrix, polygon.reshape(4, 2).tolist()))
    return results

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 recognize_sudoku.py IMAGE_PATH")

    image_path = sys.argv[1]
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    results = recognize_sudokus(image)

    print(f"Detected grids: {len(results)}")
    for index, (matrix, corners) in enumerate(results, start = 1):
        print(f"\nGrid {index}")
        for row in matrix:
            print(*row)
        print("Corners:", *corners)

if __name__ == "__main__":
    main()
