"""Generate notebooks/train_kaggle.ipynb (edit the cells here, then re-run).

python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    (
        "markdown",
        """# Train the defect classifier on a free GPU (Kaggle or Colab)

1. Kaggle: Settings → Accelerator → *GPU T4*, Internet *on*. Colab: Runtime → *T4 GPU*.
2. Get MVTec AD (CC BY-NC-SA 4.0): download it from mvtec.com after accepting the license and upload it,
   or add a Kaggle copy of "MVTec AD" as notebook input (check that copy's license).
3. Run all cells, then download `models.zip` and unzip it into your repo's `models/` folder.""",
    ),
    (
        "code",
        """# Project code (edit to your GitHub repo)
REPO_URL = "https://github.com/KuroloffS/defect-detection-onnx.git"
import os, sys
if not os.path.exists("project"):
    !git clone -q {REPO_URL} project
%cd project
!pip install -q timm onnx onnxscript onnxruntime
sys.path.insert(0, "src")
os.environ["PYTHONPATH"] = os.path.abspath("src")  # for the `!python -m ...` commands""",
    ),
    (
        "code",
        """# Where the MVTec folders are: <DATA>/<category>/train/good, <DATA>/<category>/test/<defect>
DATA = "/kaggle/input/mvtec-ad"   # change to your path; check with !ls
!ls {DATA} | head""",
    ),
    (
        "code",
        """# Fine-tune an ImageNet-pretrained ResNet-18 (about 10 epochs; early stopping on validation PR-AUC)
!python -m defect.train --data {DATA} --epochs 10 --batch-size 32 --workers 2""",
    ),
    (
        "code",
        """# Export to ONNX, quantize to INT8, and benchmark on this machine's CPU
!python -m defect.export_onnx
!python -m defect.quantize
!python -m defect.benchmark --threads 2 --runs 50""",
    ),
    (
        "code",
        """# Download this and unzip into your repo (models/ and results/)
!zip -qr models.zip models results
print("Download models.zip (Kaggle: Output panel, Colab: Files panel)")""",
    ),
    (
        "markdown",
        """Benchmark again on your own laptop (`make benchmark`) for the README: latency depends on the CPU.""",
    ),
]


def build() -> dict:
    cells = []
    for i, (kind, source) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = ROOT / "notebooks" / "train_kaggle.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")
