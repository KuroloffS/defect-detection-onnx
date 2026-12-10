"""Static INT8 quantization with ONNX Runtime.

Weights AND activations become 8-bit integers. Activations need ranges, so a few hundred
real training images are run through the model first ("calibration"). For CNNs, static
quantization speeds up CPU inference much more than dynamic quantization does.

Usage:
    python -m defect.quantize --fp32 models/model.onnx --out models/model.int8.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from defect.transforms import preprocess


class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths: list[str], image_size: int, input_name: str = "image"):
        self._batches = iter({input_name: preprocess(Image.open(path), image_size)[None]} for path in image_paths)

    def get_next(self) -> dict | None:
        return next(self._batches, None)


def quantize(fp32_path: str | Path, out_path: str | Path, calibration_paths: list[str], image_size: int) -> Path:
    fp32_path, out_path = Path(fp32_path), Path(out_path)
    prepared = fp32_path.with_name(fp32_path.stem + ".prep.onnx")
    quant_pre_process(str(fp32_path), str(prepared))  # shape inference + graph clean-up
    quantize_static(
        str(prepared),
        str(out_path),
        ImageCalibrationReader(calibration_paths, image_size),
        quant_format=QuantFormat.QDQ,
        per_channel=True,  # one scale per output channel: more accurate for conv weights
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    prepared.unlink(missing_ok=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--fp32", default="models/model.onnx")
    parser.add_argument("--out", default="models/model.int8.onnx")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--calibration-images", type=int, default=200)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    meta = json.loads((models_dir / "model.json").read_text())
    splits = pd.read_csv(models_dir / "splits.csv")
    train = splits[splits["split"] == "train"]
    paths = train.sample(min(args.calibration_images, len(train)), random_state=0)["path"].tolist()
    path = quantize(args.fp32, args.out, paths, meta["image_size"])
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB) using {len(paths)} calibration images")


if __name__ == "__main__":
    main()
