"""Export the checked-in recognizer. Run with python -m models.export_onnx."""

from pathlib import Path

import torch

from recognize_sudoku import load_model


def main():
    model = load_model()
    if model.global_pool.output_size != 1:
        raise ValueError("The web export expects one value per feature map.")
    model.global_pool = torch.nn.MaxPool2d(10)
    path = Path(__file__).with_name("best_weights.onnx")
    torch.onnx.export(
        model, (torch.zeros(81, 1, 40, 40),), path, opset_version=17,
        input_names=["cells"], output_names=["scores"], dynamo=False,
    )


if __name__ == "__main__":
    main()
