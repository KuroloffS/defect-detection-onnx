"""Fine-tune a pretrained CNN to tell good parts from defective ones.

Usage (GPU recommended: Kaggle or Colab T4):
    python -m defect.train --data data/mvtec --epochs 10
    python -m defect.train --data data/mvtec --categories bottle screw --backbone efficientnet_b0
    python -m defect.train --data data/synthetic --image-size 96 --epochs 3 --no-pretrained   # quick CPU try

Writes models/model.pt (weights), models/model.json (settings + metrics), models/splits.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from defect import CLASS_NAMES
from defect.data import scan_mvtec, split_dataset
from defect.metrics import classification_metrics, threshold_for_recall
from defect.model import DefectDataset, create_model, predict_probabilities, save_checkpoint


def train(
    data_root: str | Path,
    out_dir: str | Path = "models",
    backbone: str = "resnet18",
    image_size: int = 224,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    pretrained: bool = True,
    patience: int = 3,
    target_recall: float = 0.95,
    categories: list[str] | None = None,
    num_workers: int = 2,
    use_mlflow: bool = False,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    frame = scan_mvtec(data_root, categories)
    train_df, val_df, test_df = split_dataset(frame, seed=seed)
    splits = [train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")]
    pd.concat(splits).to_csv(out_dir / "splits.csv", index=False)

    model = create_model(backbone, pretrained=pretrained).to(device)
    # Defects are the minority: weight the loss so the model can't ignore them
    counts = np.bincount(train_df["label"], minlength=2)
    class_weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")  # mixed precision on GPU
    loader = DataLoader(
        DefectDataset(train_df, image_size, train=True, seed=seed),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=len(train_df) > batch_size,
    )

    best_score, best_state, bad_epochs, history = -1.0, None, 0, []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(labels)
        scheduler.step()

        val_probs = predict_probabilities(model, val_df, image_size, device=device, num_workers=num_workers)
        val_pr_auc = float(average_precision_score(val_df["label"], val_probs))
        history.append(
            {"epoch": epoch, "train_loss": round(running / len(train_df), 4), "val_pr_auc": round(val_pr_auc, 4)}
        )
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}  val PR-AUC {val_pr_auc:.4f}")

        if val_pr_auc > best_score:  # early stopping on a threshold-free metric
            best_score, bad_epochs = val_pr_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"No improvement for {patience} epochs, stopping.")
                break

    model.load_state_dict(best_state)
    val_probs = predict_probabilities(model, val_df, image_size, device=device, num_workers=num_workers)
    threshold = threshold_for_recall(val_df["label"], val_probs, target_recall)
    test_probs = predict_probabilities(model, test_df, image_size, device=device, num_workers=num_workers)

    meta = {
        "backbone": backbone,
        "image_size": image_size,
        "class_names": CLASS_NAMES,
        "threshold": threshold,
        "target_recall": target_recall,
        "pretrained": pretrained,
        "epochs_trained": len(history),
        "train_seconds": round(time.perf_counter() - started, 1),
        "device": device,
        "images": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "categories": sorted(frame["category"].unique().tolist()),
        "history": history,
        "val_metrics": classification_metrics(val_df["label"], val_probs, threshold),
        "test_metrics": classification_metrics(test_df["label"], test_probs, threshold),
    }
    save_checkpoint(model.cpu(), meta, out_dir / "model.pt")
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2))
    if use_mlflow:
        _log_mlflow(meta, out_dir)
    return meta


def _log_mlflow(meta: dict, out_dir: Path) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("defect-detection")
    with mlflow.start_run():
        mlflow.log_params({k: meta[k] for k in ("backbone", "image_size", "target_recall", "pretrained")})
        for row in meta["history"]:
            mlflow.log_metrics({"train_loss": row["train_loss"], "val_pr_auc": row["val_pr_auc"]}, step=row["epoch"])
        mlflow.log_metrics({f"test_{k}": v for k, v in meta["test_metrics"].items() if isinstance(v, float)})
        mlflow.log_artifact(str(out_dir / "model.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", required=True, help="MVTec-style root folder")
    parser.add_argument("--out", default="models")
    parser.add_argument("--backbone", default="resnet18", help="any timm model, e.g. efficientnet_b0")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-pretrained", action="store_true", help="random init (no download; much worse)")
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    meta = train(
        args.data,
        args.out,
        args.backbone,
        args.image_size,
        args.epochs,
        args.batch_size,
        args.lr,
        not args.no_pretrained,
        target_recall=args.target_recall,
        categories=args.categories,
        num_workers=args.workers,
        use_mlflow=args.mlflow,
    )
    print(json.dumps(meta["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
