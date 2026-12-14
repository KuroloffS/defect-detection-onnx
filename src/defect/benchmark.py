"""Compare PyTorch FP32, ONNX FP32 and ONNX INT8 on the same test images and the same CPU.

Reports accuracy at the trained threshold, file size, single-image latency (p50/p95) and
batch throughput. Writes results/benchmark.json and results/benchmark.md.

Usage:
    python -m defect.benchmark --models-dir models --threads 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from defect.inference import OnnxDefectClassifier
from defect.metrics import classification_metrics
from defect.model import load_checkpoint
from defect.transforms import preprocess


def timed(fn, warmup: int, runs: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - started) * 1000)
    return float(np.percentile(timings, 50)), float(np.percentile(timings, 95))


def benchmark(
    models_dir: str | Path = "models",
    out_dir: str | Path = "results",
    threads: int = 4,
    runs: int = 100,
    batch_size: int = 16,
) -> list[dict]:
    models_dir, out_dir = Path(models_dir), Path(out_dir)
    meta = json.loads((models_dir / "model.json").read_text())
    size, threshold = meta["image_size"], meta["threshold"]
    test = pd.read_csv(models_dir / "splits.csv").query("split == 'test'")
    images = np.stack([preprocess(Image.open(p), size) for p in test["path"]])
    labels = test["label"].to_numpy()
    batch = images[:batch_size]

    torch.set_num_threads(threads)
    model, _ = load_checkpoint(models_dir / "model.pt")

    def torch_probs(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(x)), dim=1)[:, 1].numpy()

    variants = [("PyTorch FP32", models_dir / "model.pt", torch_probs)]
    for name, file in (("ONNX FP32", "model.onnx"), ("ONNX INT8", "model.int8.onnx")):
        if (models_dir / file).exists():
            classifier = OnnxDefectClassifier(models_dir / file, models_dir / "model.json", threads=threads)
            variants.append((name, models_dir / file, classifier.probabilities))

    rows = []
    for name, path, probs_fn in variants:
        probabilities = np.concatenate([probs_fn(images[i : i + 64]) for i in range(0, len(images), 64)])
        p50, p95 = timed(lambda fn=probs_fn: fn(images[:1]), warmup=5, runs=runs)
        batch_p50, _ = timed(lambda fn=probs_fn: fn(batch), warmup=2, runs=max(5, runs // 10))
        metrics = classification_metrics(labels, probabilities, threshold)
        rows.append(
            {
                "variant": name,
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "images_per_s": round(len(batch) / (batch_p50 / 1000), 1),
                "f1": metrics["f1"],
                "defect_recall": metrics["defect_recall"],
                "roc_auc": metrics["roc_auc"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps({"threads": threads, "rows": rows}, indent=2))
    (out_dir / "benchmark.md").write_text(to_markdown(rows, threads))
    return rows


def to_markdown(rows: list[dict], threads: int) -> str:
    lines = [
        f"CPU, {threads} threads, batch 1 latency and batch-16 throughput.",
        "",
        "| Variant | Size (MB) | p50 (ms) | p95 (ms) | Images/s | F1 | Defect recall | ROC-AUC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['size_mb']} | {r['p50_ms']} | {r['p95_ms']} | {r['images_per_s']} "
            f"| {r['f1']} | {r['defect_recall']} | {r['roc_auc']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", default="results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    rows = benchmark(args.models_dir, args.out, args.threads, args.runs)
    print(to_markdown(rows, args.threads))


if __name__ == "__main__":
    main()
