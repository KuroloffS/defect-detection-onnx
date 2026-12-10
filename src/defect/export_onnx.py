"""Export the trained PyTorch model to ONNX and check that both give the same outputs.

Usage:
    python -m defect.export_onnx --checkpoint models/model.pt --out models/model.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from defect.model import load_checkpoint


def export(
    checkpoint: str | Path = "models/model.pt", out_path: str | Path = "models/model.onnx", opset: int = 18
) -> tuple[Path, float]:
    model, meta = load_checkpoint(checkpoint)
    size = meta["image_size"]
    out_path = Path(out_path)
    dummy = torch.randn(1, 3, size, size)
    try:  # the modern exporter (torch.export based)
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            dynamo=True,
            external_data=False,
            opset_version=opset,
            input_names=["image"],
            output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch", max=512)},),
        )
    except Exception as error:  # fall back to the classic TorchScript exporter
        print(f"dynamo export failed ({type(error).__name__}), using the classic exporter")
        torch.onnx.export(
            model,
            (dummy,),
            str(out_path),
            dynamo=False,
            opset_version=opset,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )
    onnx.checker.check_model(onnx.load(str(out_path)))

    batch = torch.randn(4, 3, size, size)
    with torch.no_grad():
        expected = model(batch).numpy()
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": batch.numpy()})[0]
    max_diff = float(np.abs(expected - actual).max())
    return out_path, max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export to ONNX")
    parser.add_argument("--checkpoint", default="models/model.pt")
    parser.add_argument("--out", default="models/model.onnx")
    args = parser.parse_args()
    path, max_diff = export(args.checkpoint, args.out)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB); max |PyTorch - ONNX| = {max_diff:.2e}")


if __name__ == "__main__":
    main()
