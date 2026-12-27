import base64
import json
import logging
import os
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

# Set the codec's allocation limit before loading OpenCV.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "1000000")

import cv2
import numpy as np

from detect_grid import extract_cells
from recognize_sudoku import recognize_sudokus
from sudoku_pipeline import render_grids, solve_grids


MAX_BYTES = 3_900_000
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_weights.onnx"
MODEL_LOCK = Lock()
model = None
cv2.setNumThreads(1)


def predict_cells(warped):
    global model

    cells = np.stack(extract_cells(warped)).astype(np.float32)[:, None] / 255
    with MODEL_LOCK:
        if model is None:
            model = cv2.dnn.readNetFromONNX(str(MODEL_PATH))
        model.setInput(cells)
        scores = model.forward()
    return scores.argmax(axis=1).reshape(9, 9).tolist()


def read_edits(header):
    if len(header) > 8000:
        raise ValueError("Too many grid edits in one request.")
    values = json.loads(header)
    if not isinstance(values, dict):
        raise ValueError("Invalid grid edits.")
    edits = {}
    for key, matrix in values.items():
        if not (key.isascii() and key.isdecimal() and 1 <= int(key) <= 81):
            raise ValueError("Invalid grid number.")
        if not isinstance(matrix, list) or len(matrix) != 9:
            raise ValueError("Each grid must have nine rows.")
        for row in matrix:
            if not isinstance(row, list) or len(row) != 9:
                raise ValueError("Each row must have nine cells.")
            if any(type(value) is not int or not 0 <= value <= 9 for value in row):
                raise ValueError("Use digits 1 to 9, or 0 for an empty cell.")
        edits[int(key)] = matrix
    return edits


def decode_image(data):
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_webp = data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    if not (is_png or is_jpeg or is_webp):
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


class handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/solve":
            self.send_json(404, {"error": "This endpoint does not exist."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self.send_json(413, {"error": "Please choose a smaller JPG, PNG or WebP image."})
            return
        try:
            edits = read_edits(self.headers.get("X-Grid-Edits", "{}"))
        except (ValueError, RecursionError):
            self.send_json(400, {"error": "The grid edits are invalid. Please check the digits."})
            return

        image = decode_image(self.rfile.read(length))
        if image is None:
            self.send_json(415, {"error": "This image could not be opened. Try a JPG, PNG or WebP."})
            return
        if image.shape[0] * image.shape[1] > 1_000_000:
            self.send_json(413, {"error": "Please choose a smaller image."})
            return

        try:
            recognized = recognize_sudokus(image, predict=predict_cells)
            if not recognized:
                self.send_json(422, {"error": "No Sudoku grid found. Try a closer photo with all four corners visible."})
                return
            if any(index > len(recognized) for index in edits):
                self.send_json(400, {"error": "An edited grid could not be found in this image."})
                return
            results = solve_grids(recognized, edits)
            ok, png = cv2.imencode(".png", render_grids(image, results))
            if not ok:
                raise RuntimeError("Could not encode the result.")
        except Exception:
            logging.exception("Sudoku processing failed")
            self.send_json(500, {"error": "Something went wrong while processing this image. Please try again."})
            return

        self.send_json(200, {
            "image": base64.b64encode(png).decode("ascii"),
            "grids": [
                {"index": grid.index, "corners": grid.corners, "clues": grid.clues, "error": grid.error}
                for grid in results
            ],
        })
